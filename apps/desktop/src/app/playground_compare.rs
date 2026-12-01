//! Playground Model A/B comparison lifecycle, cancellation, freshness checks, and annotated
//! PNG / JSON file export.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use folo_ui::{Context, SharedString};

use crate::api::*;
use crate::screens::playground::{
    CompareClassFilter, ComparePaneCaption, CompareSideExport, ExportPalette, PlayPredMeta,
    compare_detections_json, compare_pane_caption_parts, effective_conf, export_filename,
    filter_detections_with_per_class, pick_default_model_b, render_annotated_compare_png,
    render_annotated_single_png, render_image_to_rgba, summarize_comparison, thresholds_match,
    write_export_bytes,
};
use crate::store::Load;
use crate::theme::theme;
use crate::ui::*;

use super::playground::normalize_box_names;
use super::{FoloApp, PLAY_CONF_FLOOR, Route, act};

impl FoloApp {
    fn meta_is_fresh(
        &self,
        meta: &PlayPredMeta,
        model_id: &str,
        per_class: &BTreeMap<u32, f32>,
        e2e: bool,
    ) -> bool {
        meta.matches_current(
            self.play_image_gen,
            model_id,
            self.play_iou,
            self.play_target,
            self.play_conf,
            per_class,
            e2e,
        )
    }

    /// True when Model A's `Load::Ready` prediction matches current stage, model, device, IoU, and thresholds.
    pub(crate) fn pred_a_is_fresh(&self) -> bool {
        if self.play_pred_pending || self.play_pred.ready().is_none() {
            return false;
        }
        let Some(model_id) = self.play_model.as_deref() else { return false };
        match &self.play_compare.pred_a_meta {
            Some(meta) => {
                self.meta_is_fresh(meta, model_id, &self.play_thresholds.per_class, self.play_a_e2e())
            }
            None => {
                self.play_pred_for.as_ref().is_none_or(|(g, m)| *g == self.play_image_gen && m == model_id)
            }
        }
    }

    /// True when Model B's `Load::Ready` prediction matches current stage, model, device, IoU, and thresholds.
    pub(crate) fn pred_b_is_fresh(&self) -> bool {
        if self.play_compare.pred_b_pending || self.play_compare.pred_b.ready().is_none() {
            return false;
        }
        let Some(model_id) = self.play_compare.model_b.as_deref() else { return false };
        let per_b = self.play_per_class_b();
        self.play_compare
            .pred_b_meta
            .as_ref()
            .is_some_and(|meta| self.meta_is_fresh(meta, model_id, &per_b, self.play_b_e2e()))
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

    pub(crate) fn has_play_export_json(&self) -> bool {
        self.play_image.is_some()
            && !self.play_stage_excluded_by_qa()
            && (self.pred_a_is_fresh() || (self.play_compare.enabled && self.pred_b_is_fresh()))
    }

    fn cancel_pred_b_in_flight(&mut self) {
        self.play_compare.pred_b_seq += 1;
        let _ = crate::local::Ticket::take(&self.play_compare.line_b);
        self.play_compare.pred_b_pending = false;
        self.play_compare.pred_b_dim = false;
    }

    /// Enables or disables Compare A/B mode in Playground.
    pub fn set_play_compare(&mut self, enabled: bool, cx: &mut Context<Self>) {
        if self.play_compare.enabled == enabled {
            return;
        }
        self.cancel_play_batch();
        self.play_compare.enabled = enabled;
        self.play_drag = None;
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
            self.play_compare.model_b = Some(m.id.clone());
            self.play_compare.model_b_run = m.run_id.clone();
            self.play_compare.model_b_gone = None;
        }
    }

    pub fn pick_play_model_b(&mut self, id: String, cx: &mut Context<Self>) {
        if self.play_compare.model_b.as_deref() != Some(id.as_str()) {
            self.play_compare.clear_hover();
        }
        self.play_compare.model_b_run = self.store.model(&id).and_then(|m| m.run_id.clone());
        self.play_compare.model_b = Some(id);
        self.play_compare.model_b_gone = None;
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
        self.invalidate_play_batch();
        self.play_pred_seq += 1;
        self.play_compare.pred_b_seq += 1;
        let _ = crate::local::Ticket::take(&self.play_line);
        let _ = crate::local::Ticket::take(&self.play_compare.line_b);
        let a_pending = std::mem::replace(&mut self.play_pred_pending, false);
        let b_pending = std::mem::replace(&mut self.play_compare.pred_b_pending, false);

        let prev_a_classes = self.play_shown_model().map(|m| m.classes.clone());
        let next_a_id = self.play_compare.model_b.clone();
        std::mem::swap(&mut self.play_model, &mut self.play_compare.model_b);
        std::mem::swap(&mut self.play_model_run, &mut self.play_compare.model_b_run);
        std::mem::swap(&mut self.play_pred, &mut self.play_compare.pred_b);
        std::mem::swap(&mut self.play_pred_for, &mut self.play_compare.pred_b_for);
        std::mem::swap(&mut self.play_compare.pred_a_meta, &mut self.play_compare.pred_b_meta);
        std::mem::swap(&mut self.play_pred_dim, &mut self.play_compare.pred_b_dim);
        std::mem::swap(&mut self.play_fetched_floor, &mut self.play_compare.fetched_floor_b);
        std::mem::swap(&mut self.play_fetched_per_class, &mut self.play_compare.fetched_per_class_b);
        self.remap_play_thresholds_for_model(prev_a_classes, next_a_id.as_deref());
        self.play_compare.class_filter = match self.play_compare.class_filter {
            CompareClassFilter::OnlyA => CompareClassFilter::OnlyB,
            CompareClassFilter::OnlyB => CompareClassFilter::OnlyA,
            other => other,
        };
        self.clear_play_hover();
        self.play_compare.clear_hover();
        self.play_class = None;

        if self.play_image.is_some() {
            if b_pending
                || matches!(self.play_pred, Load::Loading)
                || (matches!(self.play_pred, Load::Ready(_)) && !self.pred_a_is_fresh())
            {
                self.run_predict(cx);
            }
            if a_pending
                || matches!(self.play_compare.pred_b, Load::Loading)
                || (matches!(self.play_compare.pred_b, Load::Ready(_)) && !self.pred_b_is_fresh())
            {
                self.run_predict_b(cx);
            }
        }
        cx.notify();
    }

    pub fn play_shown_model_b(&self) -> Option<&Model> {
        self.store.model(self.play_compare.model_b.as_deref()?)
    }

    pub(super) fn play_model_b_made_by(&self, run: &str, made: &[String]) -> bool {
        self.play_compare.model_b.as_ref().is_some_and(|m| made.contains(m))
            || self.play_compare.model_b_run.as_deref() == Some(run)
    }

    pub(super) fn drop_play_model_b(&mut self, name: Option<String>) {
        self.play_compare.model_b = None;
        self.play_compare.model_b_run = None;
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
        if let Some(gone) = self
            .play_compare
            .model_b_gone
            .take()
            .filter(|_| self.play_image.is_some() || self.route == Route::Playground)
        {
            let body = next.as_ref().map_or_else(
                || "No other model is left.".to_string(),
                |(_, name, _)| format!("Model B now uses {name}."),
            );
            self.toast(Tone::Neutral, format!("{gone} was deleted"), Some(body.into()), cx);
        }
        if let Some((id, _, run)) = next {
            self.play_compare.model_b = Some(id);
            self.play_compare.model_b_run = run;
            self.run_predict_b(cx);
        }
    }

    pub(super) fn clear_play_pred_b(&mut self) {
        self.cancel_pred_b_in_flight();
        self.play_compare.pred_b = Load::Idle;
        self.play_compare.pred_b_for = None;
        self.play_compare.pred_b_meta = None;
        self.play_compare.clear_hover();
    }

    pub fn rerun_predict_b(&mut self, cx: &mut Context<Self>) {
        self.play_compare.pred_b_for = None;
        self.play_compare.pred_b_meta = None;
        self.play_compare.pred_b_dim = false;
        self.run_predict_b(cx);
    }

    /// Runs real inference for Model B (server or local GPU/CPU) with independent sequence cancellation.
    pub fn run_predict_b(&mut self, cx: &mut Context<Self>) {
        if !self.play_compare.enabled {
            return;
        }
        self.ensure_play_model_b();
        let Some(model) = self.play_compare.model_b.clone() else { return };
        if self.play_image.is_none() {
            return;
        }
        let per_b = self.play_per_class_b();
        self.play_compare.pred_b_seq += 1;
        let seq = self.play_compare.pred_b_seq;
        let line = self.play_compare.line_b.clone();
        let Some((floor, key)) =
            self.dispatch_stage_predict(model, per_b.clone(), &line, cx, move |this, key, meta, r, _| {
                this.play_pred_b_answered_with_meta(seq, key, Some(meta), r);
            })
        else {
            return;
        };
        self.play_compare.fetched_floor_b = floor;
        self.play_compare.fetched_per_class_b = per_b;
        if self.play_compare.pred_b_for.as_ref() != Some(&key) {
            self.play_compare.pred_b = Load::Loading;
            self.play_compare.pred_b_meta = None;
            self.play_compare.clear_hover();
        }
        self.play_compare.pred_b_pending = true;
    }

    #[cfg(test)]
    pub(super) fn play_pred_b_answered(
        &mut self,
        seq: u64,
        key: (u64, String),
        r: ApiResult<PredictResponse>,
    ) {
        self.play_pred_b_answered_with_meta(seq, key, None, r);
    }

    fn play_pred_b_answered_with_meta(
        &mut self,
        seq: u64,
        key: (u64, String),
        meta: Option<PlayPredMeta>,
        r: ApiResult<PredictResponse>,
    ) {
        if seq != self.play_compare.pred_b_seq {
            return;
        }
        if let Err(e) = &r
            && e.code == "server_unreachable"
        {
            self.store.note_reachability(Some(e));
        }
        let r = r.map(|mut p| {
            normalize_box_names(&mut p);
            p
        });
        self.play_compare.pred_b_meta = if r.is_ok() { meta } else { None };
        self.play_compare.pred_b = r.into();
        self.play_compare.pred_b_for = Some(key);
        self.play_compare.pred_b_pending = false;
        self.play_compare.pred_b_dim = false;
        self.play_compare.clear_hover();
    }

    fn filter_boxes_a<'a>(&self, boxes: &'a [ScoredBox]) -> Vec<&'a ScoredBox> {
        filter_detections_with_per_class(
            boxes,
            self.play_conf,
            &self.play_thresholds.per_class,
            self.play_effective_class(),
        )
    }

    fn play_model_name(&self, is_b: bool) -> &str {
        if is_b {
            self.play_shown_model_b()
                .map(|m| m.name.as_str())
                .or(self.play_compare.model_b.as_deref())
                .unwrap_or("model-b")
        } else {
            self.play_shown_model()
                .map(|m| m.name.as_str())
                .or(self.play_model.as_deref())
                .unwrap_or("model-a")
        }
    }

    /// Builds the current Playground JSON export payload (Single or Compare mode) from fresh predictions.
    pub(crate) fn build_play_export_json(&self) -> Option<anyhow::Result<(String, String, String)>> {
        if self.play_stage_excluded_by_qa() {
            return None;
        }
        let img = self.play_image.as_ref()?;
        let image_name = img.name.as_ref();
        let (model_a_name, e2e_a, eff_class) =
            (self.play_model_name(false), self.play_a_e2e(), self.play_effective_class());
        let pred_a = self.pred_a_is_fresh().then(|| self.play_pred.ready()).flatten();

        if !self.play_compare.enabled {
            let vis = self.filter_boxes_a(&pred_a?.boxes);
            let json = crate::screens::playground::detections_json(
                model_a_name,
                image_name,
                self.play_conf,
                Some(&self.play_thresholds.per_class),
                (!e2e_a).then_some(self.play_iou),
                eff_class,
                &vis,
            );
            return Some(json.map(|s| {
                (s, export_filename(image_name, model_a_name, None, "json"), plural(vis.len(), "detection"))
            }));
        }

        let pred_b = self.pred_b_is_fresh().then(|| self.play_compare.pred_b.ready()).flatten();
        if pred_a.is_none() && pred_b.is_none() {
            return None;
        }
        let (model_b_name, e2e_b) = (self.play_model_name(true), self.play_b_e2e());
        let vis_a = pred_a.map(|p| self.filter_boxes_a(&p.boxes));
        let vis_b = pred_b.map(|p| self.filter_detections_b(&p.boxes));
        let per_class_b = self.play_per_class_b();
        let cmp = summarize_comparison(vis_a.as_deref(), vis_b.as_deref(), pred_a, pred_b);
        fn make_side<'a>(
            model: &'a str,
            model_id: &'a str,
            iou: Option<f32>,
            per_class: &'a BTreeMap<u32, f32>,
            pred: Option<&'a PredictResponse>,
            boxes: Option<&'a Vec<&'a ScoredBox>>,
        ) -> Option<CompareSideExport<'a>> {
            pred.zip(boxes).map(|(pred, boxes)| CompareSideExport {
                model,
                model_id,
                iou,
                per_class_conf: (!per_class.is_empty()).then_some(per_class),
                pred,
                boxes,
            })
        }
        let side_a = make_side(
            model_a_name,
            self.play_model.as_deref().unwrap_or(""),
            (!e2e_a).then_some(self.play_iou),
            &self.play_thresholds.per_class,
            pred_a,
            vis_a.as_ref(),
        );
        let side_b = make_side(
            model_b_name,
            self.play_compare.model_b.as_deref().unwrap_or(""),
            (!e2e_b).then_some(self.play_iou),
            &per_class_b,
            pred_b,
            vis_b.as_ref(),
        );
        let json = compare_detections_json(
            image_name,
            (img.width, img.height),
            self.play_conf,
            Some(&self.play_thresholds.per_class),
            (!(e2e_a && e2e_b)).then_some(self.play_iou),
            eff_class,
            &cmp,
            side_a.as_ref(),
            side_b.as_ref(),
        );
        let summary = if let (Some(a), Some(b)) = (cmp.count_a, cmp.count_b) {
            format!(
                "A {a} · B {b} · {} both, {} only A, {} only B",
                cmp.shared_classes.len(),
                cmp.only_a_classes.len(),
                cmp.only_b_classes.len(),
            )
        } else {
            let fmt = |c: Option<usize>| c.map_or_else(|| "—".to_string(), |n| n.to_string());
            format!("A {} · B {}", fmt(cmp.count_a), fmt(cmp.count_b))
        };
        Some(
            json.map(|s| (s, export_filename(image_name, model_a_name, Some(model_b_name), "json"), summary)),
        )
    }

    /// Filters Model B detections by effective per-class confidence and active class filter.
    pub(crate) fn filter_detections_b<'a>(&self, boxes: &'a [ScoredBox]) -> Vec<&'a ScoredBox> {
        let per_b = self.play_per_class_b();
        let target = self.play_effective_class().map(|cid| (cid, self.play_class_name(cid)));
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
                    let reveal = path.clone();
                    let shown = display_path(&path.to_string_lossy());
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

    pub(super) fn save_export_bytes(
        &mut self,
        suggested: String,
        ok_title: impl Into<SharedString>,
        err_title: impl Into<SharedString>,
        summary: String,
        bytes_out: Vec<u8>,
        cx: &mut Context<Self>,
    ) {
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

    pub(super) fn save_text_export(
        &mut self,
        built: anyhow::Result<(String, String, String)>,
        ok_title: impl Into<SharedString>,
        err_title: impl Into<SharedString>,
        cx: &mut Context<Self>,
    ) {
        let err_title = err_title.into();
        match built {
            Ok((text, suggested, summary)) => {
                self.save_export_bytes(suggested, ok_title, err_title, summary, text.into_bytes(), cx);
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
        let (render_img, image_name) = (img.image.clone(), img.name.to_string());
        let palette = ExportPalette::from_theme(&theme(cx));
        let model_a_name = self.play_model_name(false).to_string();
        let (show_boxes, show_labels, text_system) =
            (self.play_boxes, self.play_labels, cx.text_system().clone());
        let fresh_a = self.pred_a_is_fresh().then(|| self.play_pred.ready()).flatten();
        let boxes_a: Vec<ScoredBox> =
            fresh_a.map(|p| self.filter_boxes_a(&p.boxes).into_iter().cloned().collect()).unwrap_or_default();

        let (suggested, compare_extra): (
            String,
            Option<(ComparePaneCaption, ComparePaneCaption, Vec<ScoredBox>)>,
        ) = if !self.play_compare.enabled {
            (export_filename(&image_name, &model_a_name, None, "png"), None)
        } else {
            let fresh_b = self.pred_b_is_fresh().then(|| self.play_compare.pred_b.ready()).flatten();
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
