//! Playground Model A/B comparison lifecycle and annotated PNG / JSON file exports.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use folo_ui::{Context, SharedString};

use crate::api::*;
use crate::screens::playground::{
    CompareClassFilter, ComparePaneCaption, CompareSideExport, ExportPalette, compare_detections_json,
    compare_pane_caption_parts, effective_conf, export_filename, filter_detections_with_per_class,
    pick_default_model_b, render_annotated_compare_png, render_annotated_single_png, render_image_to_rgba,
    summarize_comparison, thresholds_match, write_export_bytes,
};
use crate::store::Load;
use crate::theme::theme;
use crate::ui::*;

use super::{FoloApp, PLAY_CONF_FLOOR, act};

impl FoloApp {
    fn pred_is_fresh(&self, is_b: bool) -> bool {
        let (pending, ready, model_id, meta) = if is_b {
            (
                self.play_compare.pred_b_pending,
                self.play_compare.pred_b.ready().is_some(),
                self.play_compare.model_b.as_deref(),
                self.play_compare.pred_b_meta.as_ref(),
            )
        } else {
            (
                self.play_pred_pending,
                self.play_pred.ready().is_some(),
                self.play_model.as_deref(),
                self.play_compare.pred_a_meta.as_ref(),
            )
        };
        let Some(id) = model_id.filter(|_| !pending && ready) else { return false };
        let Some(meta) = meta else {
            return !is_b
                && self.play_pred_for.as_ref().is_none_or(|(g, m)| *g == self.play_image_gen && m == id);
        };
        let per_b;
        let per_class = if is_b {
            per_b = self.play_per_class_b();
            &per_b
        } else {
            &self.play_thresholds.per_class
        };
        let e2e = if is_b { self.play_b_e2e() } else { self.play_a_e2e() };
        meta.matches_current(
            self.play_image_gen,
            id,
            self.play_iou_setting(),
            self.play_target,
            self.play_conf,
            per_class,
            e2e,
        )
    }

    /// True when Model A's `Load::Ready` prediction matches current stage, model, device, IoU, and thresholds.
    pub(crate) fn pred_a_is_fresh(&self) -> bool {
        self.pred_is_fresh(false)
    }

    /// True when Model B's `Load::Ready` prediction matches current stage, model, device, IoU, and thresholds.
    pub(crate) fn pred_b_is_fresh(&self) -> bool {
        self.pred_is_fresh(true)
    }

    pub(super) fn pred_b_thresholds_stale(&self) -> bool {
        !thresholds_match(
            &self.play_compare.fetched_per_class_b,
            self.play_compare.fetched_floor_b,
            self.play_conf,
            &self.play_per_class_b(),
        )
    }

    pub(super) fn pred_b_needs_rerun(&self) -> bool {
        self.pred_b_thresholds_stale() || (!self.play_compare.pred_b_pending && !self.pred_b_is_fresh())
    }

    fn fresh_pred(&self, is_b: bool) -> Option<&PredictResponse> {
        if is_b {
            self.pred_b_is_fresh().then(|| self.play_compare.pred_b.ready()).flatten()
        } else {
            self.pred_a_is_fresh().then(|| self.play_pred.ready()).flatten()
        }
    }

    pub(crate) fn has_play_export_json(&self) -> bool {
        self.play_image.is_some()
            && !self.play_stage_excluded_by_qa()
            && (self.pred_a_is_fresh() || (self.play_compare.enabled && self.pred_b_is_fresh()))
    }

    fn cancel_pred_b_in_flight(&mut self) {
        self.play_compare.pred_b_seq += 1;
        let _ = crate::local::Ticket::take(&self.play_compare.line_b);
        (self.play_compare.pred_b_pending, self.play_compare.pred_b_dim) = (false, false);
    }

    /// Enables or disables Compare A/B mode in Playground.
    pub fn set_play_compare(&mut self, enabled: bool, cx: &mut Context<Self>) {
        if self.play_compare.enabled == enabled {
            return;
        }
        self.cancel_play_batch();
        (self.play_compare.enabled, self.play_drag) = (enabled, None);
        self.play_compare.clear_hover();
        if enabled {
            let cleared_class = self.play_class.take().is_some();
            self.clear_play_hover();
            self.ensure_play_model_b();
            let switched = cleared_class && self.reconcile_play_batch_active(cx);
            if !switched && self.play_image.is_some() && !self.pred_b_is_fresh() {
                self.run_predict_b(cx);
            }
        } else {
            self.cancel_pred_b_in_flight();
            self.play_compare.model_b_gone = None;
            let meta = self.play_compare.pred_b_meta.as_ref();
            self.play_compare.fetched_floor_b = meta.map_or(PLAY_CONF_FLOOR, |m| m.floor);
            self.play_compare.fetched_per_class_b =
                meta.map_or_else(Default::default, |m| m.per_class_conf.clone());
            self.play_compare.class_filter = CompareClassFilter::All;
        }
        cx.notify();
    }

    pub(crate) fn ensure_play_model_b(&mut self) {
        let Some(models) = self.store.models.ready() else { return };
        if self.play_compare.model_b.as_deref().is_some_and(|id| models.iter().any(|m| m.id == id)) {
            self.play_compare.model_b_gone = None;
            return;
        }
        if let Some(m) = pick_default_model_b(self.play_shown_model(), models) {
            (self.play_compare.model_b, self.play_compare.model_b_run, self.play_compare.model_b_gone) =
                (Some(m.id.clone()), m.run_id.clone(), None);
        }
    }

    pub fn pick_play_model_b(&mut self, id: String, cx: &mut Context<Self>) {
        if self.play_compare.model_b.as_deref() != Some(id.as_str()) {
            self.play_compare.clear_hover();
        }
        self.play_compare.model_b_run = self.store.model(&id).and_then(|m| m.run_id.clone());
        (self.play_compare.model_b, self.play_compare.model_b_gone) = (Some(id), None);
        if self.play_compare.enabled {
            self.run_predict_b(cx);
        }
        cx.notify();
    }

    /// Swaps Model A and Model B along with their cached predictions and metadata.
    pub fn swap_play_models(&mut self, cx: &mut Context<Self>) {
        if !self.play_compare.enabled {
            return;
        }
        self.ensure_play_model_b();
        if self.play_model == self.play_compare.model_b {
            return;
        }
        self.play_profile.clear();
        self.invalidate_play_batch();
        self.play_pred_seq += 1;
        self.play_compare.pred_b_seq += 1;
        let _ = crate::local::Ticket::take(&self.play_line);
        let _ = crate::local::Ticket::take(&self.play_compare.line_b);
        let a_pending = std::mem::replace(&mut self.play_pred_pending, false);
        let b_pending = std::mem::replace(&mut self.play_compare.pred_b_pending, false);
        let (prev_a_classes, next_a_id) =
            (self.play_shown_model().map(|m| m.classes.clone()), self.play_compare.model_b.clone());
        macro_rules! swap_ab {
            ($(($a:expr, $b:expr)),* $(,)?) => { $(std::mem::swap(&mut $a, &mut $b);)* };
        }
        swap_ab!(
            (self.play_model, self.play_compare.model_b),
            (self.play_model_run, self.play_compare.model_b_run),
            (self.play_pred, self.play_compare.pred_b),
            (self.play_pred_for, self.play_compare.pred_b_for),
            (self.play_compare.pred_a_meta, self.play_compare.pred_b_meta),
            (self.play_pred_dim, self.play_compare.pred_b_dim),
            (self.play_fetched_floor, self.play_compare.fetched_floor_b),
            (self.play_fetched_per_class, self.play_compare.fetched_per_class_b),
        );
        self.remap_play_thresholds_for_model(prev_a_classes, next_a_id.as_deref());
        self.play_compare.class_filter = match self.play_compare.class_filter {
            CompareClassFilter::OnlyA => CompareClassFilter::OnlyB,
            CompareClassFilter::OnlyB => CompareClassFilter::OnlyA,
            other => other,
        };
        self.clear_all_play_hover();
        self.play_class = None;
        if self.play_image.is_some() {
            let need = |pending, pred: &Load<PredictResponse>, fresh: bool| {
                pending || matches!(pred, Load::Loading) || (matches!(pred, Load::Ready(_)) && !fresh)
            };
            if need(b_pending, &self.play_pred, self.pred_a_is_fresh()) {
                self.run_predict(cx);
            }
            if need(a_pending, &self.play_compare.pred_b, self.pred_b_is_fresh()) {
                self.run_predict_b(cx);
            }
        }
        cx.notify();
    }

    pub fn play_shown_model_b(&self) -> Option<&Model> {
        self.play_model_ref(true)
    }

    pub(super) fn drop_play_model_b(&mut self, name: Option<String>) {
        (self.play_compare.model_b, self.play_compare.model_b_run) = (None, None);
        self.play_compare.model_b_gone = self.play_compare.enabled.then_some(name).flatten();
        self.clear_play_pred_b();
    }

    pub(super) fn reconcile_play_model_b(&mut self, cx: &mut Context<Self>) {
        let missing_id = {
            let Some(models) = self.store.models.ready() else { return };
            self.play_compare.model_b.clone().filter(|id| !models.iter().any(|m| m.id == *id))
        };
        if let Some(id) = missing_id {
            let name = self.deleted.get(&id).cloned().unwrap_or(id);
            self.drop_play_model_b(Some(name));
        }
        if !self.play_compare.enabled {
            self.play_compare.model_b_gone = None;
            return;
        }
        if self.play_compare.model_b.is_some() {
            if self.play_image.is_some()
                && (self.pred_b_thresholds_stale()
                    || (!self.play_compare.pred_b_pending
                        && matches!(self.play_compare.pred_b, Load::Ready(_))
                        && !self.pred_b_is_fresh()))
            {
                self.run_predict_b(cx);
            }
            return;
        }
        let next = self.store.models.ready().and_then(|models| {
            pick_default_model_b(self.play_shown_model(), models)
                .map(|m| (m.id.clone(), m.name.clone(), m.run_id.clone()))
        });
        let body = next.as_ref().map_or_else(
            || "No other model is left.".to_string(),
            |(_, name, _)| format!("Model B now uses {name}."),
        );
        let gone = self.play_compare.model_b_gone.take();
        self.toast_deleted_model(gone, body, cx);
        if let Some((id, _, run)) = next {
            (self.play_compare.model_b, self.play_compare.model_b_run) = (Some(id), run);
            self.run_predict_b(cx);
        }
    }

    pub(super) fn clear_play_pred_b(&mut self) {
        self.cancel_pred_b_in_flight();
        self.clear_stage_pred(true);
        self.play_compare.clear_hover();
    }

    /// Discards cached/in-flight Model B predictions when its checkpoint is replaced in place.
    pub(super) fn refresh_play_checkpoint_b(&mut self, rerun: bool, cx: &mut Context<Self>) {
        self.play_compare.model_b_run = self.play_shown_model_b().and_then(|m| m.run_id.clone());
        self.clear_play_pred_b();
        if rerun && self.play_compare.enabled && self.play_image.is_some() {
            self.run_predict_b(cx);
        }
    }

    pub fn rerun_predict_b(&mut self, cx: &mut Context<Self>) {
        self.rerun_stage_predict(true, cx);
    }

    /// Runs real inference for Model B (server or local GPU/CPU) with independent sequence cancellation.
    pub fn run_predict_b(&mut self, cx: &mut Context<Self>) {
        self.start_stage_predict(true, cx);
    }

    #[cfg(test)]
    pub(super) fn play_pred_b_answered(
        &mut self,
        seq: u64,
        key: (u64, String),
        r: ApiResult<PredictResponse>,
    ) {
        self.finish_stage_predict(true, seq, key, None, r);
    }

    fn filter_boxes_a<'a>(&self, boxes: &'a [ScoredBox]) -> Vec<&'a ScoredBox> {
        filter_detections_with_per_class(
            boxes,
            self.play_conf,
            &self.play_thresholds.per_class,
            self.play_effective_class(),
        )
    }

    pub(crate) fn prediction_truncated(&self, is_b: bool) -> bool {
        let meta = if is_b { &self.play_compare.pred_b_meta } else { &self.play_compare.pred_a_meta };
        meta.as_ref().is_some_and(|m| m.truncated(self.play_conf)) && self.pred_is_fresh(is_b)
    }

    fn compare_side_export<'a>(
        &'a self,
        is_b: bool,
        model: &'a str,
        e2e: bool,
        per_class: &'a BTreeMap<u32, f32>,
        pred: Option<&'a PredictResponse>,
        boxes: Option<&'a [&'a ScoredBox]>,
    ) -> Option<CompareSideExport<'a>> {
        let model_id = if is_b { self.play_compare.model_b.as_deref() } else { self.play_model.as_deref() };
        pred.zip(boxes).map(|(pred, boxes)| CompareSideExport {
            truncated: self.prediction_truncated(is_b),
            model,
            model_id: model_id.unwrap_or(""),
            iou: (!e2e).then(|| pred.effective.as_ref().map_or(self.play_iou, |e| e.iou)),
            per_class_conf: (!per_class.is_empty()).then_some(per_class),
            pred,
            boxes,
        })
    }

    /// Builds the current Playground JSON export payload (Single or Compare mode) from fresh predictions.
    pub(crate) fn build_play_export_json(&self) -> Option<anyhow::Result<(String, String, String)>> {
        if self.play_stage_excluded_by_qa() {
            return None;
        }
        let img = self.play_image.as_ref()?;
        let (image_name, model_a_name, e2e_a, eff_class) =
            (img.name.as_ref(), self.play_model_name(false), self.play_a_e2e(), self.play_effective_class());
        let pred_a = self.fresh_pred(false);
        if !self.play_compare.enabled {
            let pred_a = pred_a?;
            let vis = self.filter_boxes_a(&pred_a.boxes);
            let json = crate::screens::playground::detections_json(
                self.play_inference.active(),
                pred_a.effective.as_deref(),
                self.prediction_truncated(false),
                model_a_name,
                image_name,
                self.play_conf,
                Some(&self.play_thresholds.per_class),
                (!e2e_a).then(|| pred_a.effective.as_ref().map_or(self.play_iou, |e| e.iou)),
                eff_class,
                &vis,
            );
            return Some(json.map(|s| {
                (s, export_filename(image_name, model_a_name, None, "json"), plural(vis.len(), "detection"))
            }));
        }
        let pred_b = self.fresh_pred(true);
        if pred_a.is_none() && pred_b.is_none() {
            return None;
        }
        let (model_b_name, e2e_b) = (self.play_model_name(true), self.play_b_e2e());
        let (vis_a, vis_b, per_class_b) = (
            pred_a.map(|p| self.filter_boxes_a(&p.boxes)),
            pred_b.map(|p| self.filter_detections_b(&p.boxes)),
            self.play_per_class_b(),
        );
        let cmp = summarize_comparison(vis_a.as_deref(), vis_b.as_deref(), pred_a, pred_b);
        let side_a = self.compare_side_export(
            false,
            model_a_name,
            e2e_a,
            &self.play_thresholds.per_class,
            pred_a,
            vis_a.as_deref(),
        );
        let side_b =
            self.compare_side_export(true, model_b_name, e2e_b, &per_class_b, pred_b, vis_b.as_deref());
        let json = compare_detections_json(
            self.play_inference.active(),
            image_name,
            (img.width, img.height),
            self.play_conf,
            Some(&self.play_thresholds.per_class),
            side_a.as_ref().and_then(|s| s.iou).or_else(|| side_b.as_ref().and_then(|s| s.iou)),
            eff_class,
            &cmp,
            side_a.as_ref(),
            side_b.as_ref(),
        );
        let summary = match (cmp.count_a, cmp.count_b) {
            (Some(a), Some(b)) => format!(
                "A {a} · B {b} · {} both, {} only A, {} only B",
                cmp.shared_classes.len(),
                cmp.only_a_classes.len(),
                cmp.only_b_classes.len()
            ),
            _ => {
                let fmt = |c: Option<usize>| c.map_or_else(|| "—".to_string(), |n| n.to_string());
                format!("A {} · B {}", fmt(cmp.count_a), fmt(cmp.count_b))
            }
        };
        Some(
            json.map(|s| (s, export_filename(image_name, model_a_name, Some(model_b_name), "json"), summary)),
        )
    }

    /// Filters Model B detections by effective per-class confidence and active class filter.
    pub(crate) fn filter_detections_b<'a>(&self, boxes: &'a [ScoredBox]) -> Vec<&'a ScoredBox> {
        let (per_b, target) = (
            self.play_per_class_b(),
            self.play_effective_class().map(|cid| (cid, self.play_class_name(cid))),
        );
        boxes
            .iter()
            .filter(|b| {
                b.score >= effective_conf(self.play_conf, &per_b, b.class)
                    && match &target {
                        None => true,
                        Some((_, Some(name))) => b.name == *name,
                        Some((cid, None)) => b.class == *cid,
                    }
            })
            .collect()
    }

    /// Shared save-path prompt + background writer + success/failure toast for Playground exports.
    pub(super) fn save_export_file(
        &mut self,
        suggested: String,
        ok_title: impl Into<SharedString>,
        err_title: impl Into<SharedString>,
        write: impl FnOnce(&Path) -> anyhow::Result<String> + Send + 'static,
        cx: &mut Context<Self>,
    ) {
        let (ok_title, err_title) = (ok_title.into(), err_title.into());
        let rx = cx.prompt_for_new_path(&export_default_dir(), Some(&suggested));
        cx.spawn(async move |this, cx| {
            let Some(path) = picked_save(&this, rx.await, cx) else { return };
            let write_path = path.clone();
            let res = cx.background_executor().spawn(async move { write(&write_path) }).await;
            this.update(cx, |this, cx| match res {
                Ok(detail) => {
                    let (reveal, shown) = (path.clone(), display_path(&path.to_string_lossy()));
                    this.toast_with(
                        Tone::Success,
                        ok_title,
                        Some(format!("{shown} · {detail}").into()),
                        Some(("Show in folder".into(), act(move |_, _, cx| cx.reveal_path(&reveal)))),
                        cx,
                    );
                }
                Err(e) => this.toast(Tone::Danger, err_title, Some(e.to_string().into()), cx),
            })
            .ok();
        })
        .detach();
    }

    pub(crate) fn save_text_export(
        &mut self,
        built: anyhow::Result<(String, String, String)>,
        ok_title: impl Into<SharedString>,
        err_title: impl Into<SharedString>,
        cx: &mut Context<Self>,
    ) {
        let err_title = err_title.into();
        match built {
            Ok((text, suggested, summary)) => {
                let bytes_out = text.into_bytes();
                self.save_export_file(
                    suggested,
                    ok_title,
                    err_title,
                    move |path| {
                        write_export_bytes(path, &bytes_out)?;
                        Ok(summary)
                    },
                    cx,
                );
            }
            Err(e) => self.toast(Tone::Danger, err_title, Some(e.to_string().into()), cx),
        }
    }

    pub fn export_play_json(&mut self, cx: &mut Context<Self>) {
        let Some(built) = self.build_play_export_json() else {
            return self.toast(
                Tone::Neutral,
                "Nothing to export yet",
                Some("Wait for the current prediction to finish first.".into()),
                cx,
            );
        };
        let title =
            if self.play_compare.enabled { "Exported A/B compare JSON" } else { "Exported detections JSON" };
        self.save_text_export(built, title, "JSON export failed", cx);
    }

    pub fn export_play_png(&mut self, cx: &mut Context<Self>) {
        if self.play_stage_excluded_by_qa() {
            let body = if self.play_batch_qa_zero_match() {
                "No batch images match the active QA filter."
            } else {
                "Wait for the matching batch image to finish loading first."
            };
            return self.toast(Tone::Neutral, "Nothing to export", Some(body.into()), cx);
        }
        let Some(img) = self.play_image.as_ref() else {
            return self.toast(
                Tone::Neutral,
                "Nothing to export yet",
                Some("Open an image first.".into()),
                cx,
            );
        };
        let (render_img, image_name, palette) =
            (img.image.clone(), img.name.to_string(), ExportPalette::from_theme(&theme(cx)));
        let (model_a_name, show_boxes, show_labels, text_system) = (
            self.play_model_name(false).to_string(),
            self.play_boxes,
            self.play_labels,
            cx.text_system().clone(),
        );
        let fresh_a = self.fresh_pred(false);
        let boxes_a: Vec<ScoredBox> =
            fresh_a.map(|p| self.filter_boxes_a(&p.boxes).into_iter().cloned().collect()).unwrap_or_default();
        let (suggested, compare_extra): (
            String,
            Option<(ComparePaneCaption, ComparePaneCaption, Vec<ScoredBox>)>,
        ) = if !self.play_compare.enabled {
            (export_filename(&image_name, &model_a_name, None, "png"), None)
        } else {
            let fresh_b = self.fresh_pred(true);
            let model_b_name = self.play_model_name(true).to_string();
            let boxes_b: Vec<ScoredBox> = fresh_b
                .map(|p| self.filter_detections_b(&p.boxes).into_iter().cloned().collect())
                .unwrap_or_default();
            let cap = |side, name: &str, fresh: Option<&PredictResponse>, n| {
                compare_pane_caption_parts(
                    side,
                    name,
                    fresh.map(|_| n),
                    fresh.map(|p| p.timing.total_ms),
                    fresh.is_some_and(|p| p.cold),
                )
            };
            (
                export_filename(&image_name, &model_a_name, Some(&model_b_name), "png"),
                Some((
                    cap("A", &model_a_name, fresh_a, boxes_a.len()),
                    cap("B", &model_b_name, fresh_b, boxes_b.len()),
                    boxes_b,
                )),
            )
        };
        self.save_export_file(
            suggested,
            "Exported annotated PNG",
            "PNG export failed",
            move |path| {
                let base = render_image_to_rgba(&render_img)
                    .ok_or_else(|| anyhow::anyhow!("Could not read pixels from the current image."))?;
                let png = match compare_extra {
                    None => render_annotated_single_png(
                        &base,
                        &boxes_a,
                        show_boxes,
                        show_labels,
                        &palette,
                        Some(&text_system),
                    )?,
                    Some((cap_a, cap_b, boxes_b)) => render_annotated_compare_png(
                        &base,
                        &cap_a,
                        &boxes_a,
                        &cap_b,
                        &boxes_b,
                        show_boxes,
                        show_labels,
                        &palette,
                        Some(&text_system),
                    )?,
                };
                write_export_bytes(path, &png)?;
                let (v, u) = bytes(png.len() as u64);
                Ok(format!("{v} {u}"))
            },
            cx,
        );
    }
}

pub(crate) fn export_default_dir() -> PathBuf {
    std::env::current_dir().unwrap_or_default()
}

pub(crate) fn picked_save(
    this: &folo_ui::WeakEntity<FoloApp>,
    answer: Result<anyhow::Result<Option<PathBuf>>, folo_ui::oneshot::Canceled>,
    cx: &mut folo_ui::AsyncApp,
) -> Option<PathBuf> {
    super::actions::picked_dialog(this, answer, "The save dialog didn't open", cx)
}
