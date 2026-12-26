//! Playground: staged image, Model A inference, local GPU probing, and file/dataset image intake.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use folo_ui::{Context, SharedString, Window};

use crate::api::*;
use crate::screens::playground::{CANDIDATES, EnhancedFilter, PlayPredMeta, thresholds_match};
use crate::store::*;
use crate::ui::*;

use super::{FoloApp, PlayImage, Route};

/// Starting confidence when the checkpoint has no recommended operating point.
pub(super) const DEFAULT_PLAY_CONF: f32 = 0.25;

/// Default low confidence floor fetched once so dragging the confidence slider filters locally.
pub const PLAY_CONF_FLOOR: f32 = 0.05;

/// Supported image formats decoded by `folo_data::IMAGE_EXTENSIONS`.
pub const IMAGE_FORMATS: &str = "JPEG, PNG, BMP or WebP";

pub(super) struct OpenRequest {
    pub(super) ticket: u64,
    pub(super) model: Option<(String, String)>,
}

/// Decodes an encoded image upright ([`decode_upright`]) into a GPU-ready `RenderImage` with `(w, h)`.
pub(super) fn upright_render(bytes: &[u8]) -> Option<(Arc<folo_ui::RenderImage>, u32, u32)> {
    let img = decode_upright(bytes)?;
    let (w, h) = img.dimensions();
    Some((to_render_image(ImageData::Rgba { width: w, height: h, pixels: img.into_raw() })?, w, h))
}

/// Fetches and decodes a dataset image into a [`PlayImage`], keeping encoded bytes for local runs.
pub(super) fn fetch_dataset_play_image(
    api: &dyn Backend,
    dataset_id: String,
    image_id: String,
    name: SharedString,
    batch_ref: Option<(u64, usize)>,
) -> ApiResult<PlayImage> {
    let failed = || ApiError::new("decode_failed", "Could not decode the image");
    let (image, width, height, encoded) = match api.image(&dataset_id, &image_id, None)? {
        ImageData::Encoded(b) => {
            let (image, w, h) = upright_render(&b).ok_or_else(failed)?;
            (image, w, h, Some(Arc::new(b)))
        }
        data @ ImageData::Rgba { width, height, .. } => {
            (to_render_image(data).ok_or_else(failed)?, width, height, None)
        }
    };
    Ok(PlayImage {
        name,
        input: PredictInput::Dataset { dataset_id, image_id },
        encoded,
        image,
        width,
        height,
        batch_ref,
    })
}

/// Reads and decodes a local file into a [`PlayImage`].
pub(super) fn read_local_play_image(
    path: &std::path::Path,
    name: SharedString,
    batch_ref: Option<(u64, usize)>,
    detailed_err: bool,
) -> ApiResult<PlayImage> {
    let n2 = name.to_string();
    let bytes =
        std::fs::read(path).map_err(|e| ApiError::new("read_failed", format!("Could not read {n2}: {e}")))?;
    let (image, width, height) = upright_render(&bytes).ok_or_else(|| {
        if detailed_err {
            undecodable(&n2, &bytes)
        } else {
            ApiError::new("decode_failed", format!("{n2} could not be decoded"))
        }
    })?;
    Ok(PlayImage {
        name,
        input: PredictInput::File { name: n2, bytes: Arc::new(bytes) },
        encoded: None,
        image,
        width,
        height,
        batch_ref,
    })
}

/// Ensures every detection carries a non-empty class name ("class N" fallback).
pub(super) fn normalize_box_names(pred: &mut PredictResponse) {
    for b in &mut pred.boxes {
        if b.name.trim().is_empty() {
            b.name = format!("class {}", b.class);
        }
    }
}

/// Converts a completed batch item result into stage metadata for `image_gen`.
pub(super) fn batch_item_meta(
    image_gen: u64,
    res: &crate::screens::playground::BatchItemResult,
) -> PlayPredMeta {
    PlayPredMeta {
        image_gen,
        model_id: res.model_id.clone(),
        iou: res.iou,
        target: res.target,
        floor: res.floor,
        candidate_cutoff: res.candidate_cutoff,
        per_class_conf: res.per_class_conf.clone(),
    }
}

/// Executes inference either locally (GPU/CPU) or through the connected backend.
pub(super) fn execute_predict(
    api: &dyn Backend,
    req: &PredictRequest,
    filter: Option<EnhancedFilter>,
    target: Option<crate::local::Target>,
    generation: crate::local::Generation,
    ticket: &crate::local::Ticket,
) -> ApiResult<(PredictResponse, Option<f32>)> {
    let mut result = match target {
        Some(t) => crate::local::predict(api, req, t, generation, ticket),
        None => api.predict(req),
    }?;
    let cutoff = filter.and_then(|f| f.apply(&mut result.boxes));
    Ok((result, cutoff))
}

fn engine_reads(head: &[u8]) -> bool {
    let at = |i: usize, b: &[u8]| head.get(i..i + b.len()) == Some(b);
    at(0, &[0xff, 0xd8, 0xff]) || at(0, b"\x89PNG") || at(0, b"BM") || (at(0, b"RIFF") && at(8, b"WEBP"))
}

fn undecodable(name: &str, bytes: &[u8]) -> ApiError {
    if engine_reads(bytes) {
        return ApiError::new("decode_failed", format!("{name} could not be decoded"))
            .with_hint("The file may be truncated or damaged.");
    }
    ApiError::new("unsupported_image", format!("{name} is not an image FOLO can read"))
        .with_hint(format!("Use a {IMAGE_FORMATS} file."))
}

impl PlayImage {
    /// Returns the `PredictInput` to send: dataset id for server runs, raw bytes for local runs.
    pub fn predict_input(&self, local: bool) -> PredictInput {
        match (&self.input, &self.encoded) {
            (PredictInput::Dataset { .. }, Some(bytes)) if local => {
                PredictInput::File { name: self.name.to_string(), bytes: bytes.clone() }
            }
            _ => self.input.clone(),
        }
    }

    /// Content fingerprint of file bytes when staged from a local file (`None` for dataset images).
    pub fn content_hash(&self) -> Option<u64> {
        match &self.input {
            PredictInput::File { bytes, .. } => Some(crate::screens::playground::bytes_fingerprint(bytes)),
            PredictInput::Dataset { .. } => None,
        }
    }
}

struct StagePredSlot<'a> {
    pred: &'a mut Load<PredictResponse>,
    pred_for: &'a mut Option<(u64, String)>,
    meta: &'a mut Option<PlayPredMeta>,
    pending: &'a mut bool,
    dim: &'a mut bool,
    floor: &'a mut f32,
    per_class: &'a mut BTreeMap<u32, f32>,
}

impl FoloApp {
    fn pred_slot_mut(&mut self, is_b: bool) -> StagePredSlot<'_> {
        if is_b {
            StagePredSlot {
                pred: &mut self.play_compare.pred_b,
                pred_for: &mut self.play_compare.pred_b_for,
                meta: &mut self.play_compare.pred_b_meta,
                pending: &mut self.play_compare.pred_b_pending,
                dim: &mut self.play_compare.pred_b_dim,
                floor: &mut self.play_compare.fetched_floor_b,
                per_class: &mut self.play_compare.fetched_per_class_b,
            }
        } else {
            StagePredSlot {
                pred: &mut self.play_pred,
                pred_for: &mut self.play_pred_for,
                meta: &mut self.play_compare.pred_a_meta,
                pending: &mut self.play_pred_pending,
                dim: &mut self.play_pred_dim,
                floor: &mut self.play_fetched_floor,
                per_class: &mut self.play_fetched_per_class,
            }
        }
    }

    pub(super) fn clear_stage_hover(&mut self, is_b: bool) {
        if is_b {
            self.play_compare.clear_hover();
        } else {
            self.clear_play_hover();
        }
    }

    pub(super) fn clear_stage_pred(&mut self, is_b: bool) {
        let s = self.pred_slot_mut(is_b);
        (*s.pred, *s.pred_for, *s.meta, *s.pending, *s.dim) = (Load::Idle, None, None, false, false);
    }

    pub(super) fn rerun_stage_predict(&mut self, is_b: bool, cx: &mut Context<Self>) {
        let s = self.pred_slot_mut(is_b);
        (*s.pred_for, *s.meta, *s.dim) = (None, None, false);
        self.start_stage_predict(is_b, cx);
    }

    /// Builds a `PredictRequest` and its effective confidence floor from current Playground settings.
    pub(crate) fn build_predict_request(
        &self,
        model_id: String,
        input: PredictInput,
        per_class: &BTreeMap<u32, f32>,
    ) -> (PredictRequest, f32, Option<EnhancedFilter>) {
        let preset = (!self.play_server_lacks_presets()).then_some(self.play_inference.preset);
        if self.play_inference.active().is_some() {
            let e2e = self.store.model(&model_id).is_some_and(|m| self.model_e2e(m));
            let filter = EnhancedFilter::new(
                if e2e || preset.is_some() { 1. } else { self.play_iou },
                self.play_conf,
                per_class,
            );
            let conf = filter.floor();
            let floor = if per_class.is_empty() { conf } else { self.play_conf };
            let req = PredictRequest {
                model_id,
                input,
                preset,
                conf,
                iou: if preset.is_some() { self.play_iou } else { 1. },
                iou_override: self.play_iou_override,
                max_det: CANDIDATES,
                options: self.play_inference.options(
                    if preset.is_none() {
                        Some(0.7)
                    } else {
                        self.play_iou_override.then_some(self.play_iou)
                    },
                    CANDIDATES,
                ),
                per_class_conf: None,
                conf_inclusive: false,
            };
            return (req, floor, Some(filter));
        }
        let max_det = 300;
        let (conf, per_class_conf, conf_inclusive, floor) = self.play_predict_threshold_params(per_class);
        (
            PredictRequest {
                model_id,
                input,
                preset,
                conf,
                iou: self.play_iou,
                iou_override: self.play_iou_override,
                max_det,
                options: Default::default(),
                per_class_conf,
                conf_inclusive,
            },
            floor,
            None,
        )
    }

    /// Starts Model A (`is_b = false`) or Model B (`is_b = true`) inference on the staged image.
    pub(super) fn start_stage_predict(&mut self, is_b: bool, cx: &mut Context<Self>) {
        if self.defer_enhanced_prediction() {
            return;
        }
        if is_b {
            if !self.play_compare.enabled {
                return;
            }
            self.ensure_play_model_b();
        }
        let Some(input) = self.play_image.as_ref().map(|i| i.predict_input(self.play_target.is_some()))
        else {
            return;
        };
        let (model, per_class, seq, line) = if is_b {
            let Some(m) = self.play_compare.model_b.clone() else { return };
            self.play_compare.pred_b_seq += 1;
            (m, self.play_per_class_b(), self.play_compare.pred_b_seq, self.play_compare.line_b.clone())
        } else {
            let Some(m) = self.play_model.clone() else { return };
            self.play_pred_seq += 1;
            (m, self.play_thresholds.per_class.clone(), self.play_pred_seq, self.play_line.clone())
        };
        let (req, floor, filter) = self.build_predict_request(model.clone(), input, &per_class);
        let key = (self.play_image_gen, model.clone());
        let mut meta = PlayPredMeta {
            candidate_cutoff: None,
            image_gen: self.play_image_gen,
            model_id: model,
            iou: self.play_iou_setting(),
            target: self.play_target,
            floor,
            per_class_conf: per_class.clone(),
        };
        let (target, generation, ticket, key_cb) =
            (self.play_target, crate::local::generation(), crate::local::Ticket::take(&line), key.clone());
        self.fetch(
            cx,
            move |api| execute_predict(api, &req, filter, target, generation, &ticket),
            move |this, r, cx| {
                let pred = r.map(|(pred, cutoff)| {
                    meta.iou = meta.iou.resolved(&pred);
                    meta.candidate_cutoff = cutoff;
                    pred
                });
                this.finish_stage_predict(is_b, seq, key_cb, Some(meta), pred);
                if !is_b {
                    this.reconcile_play_batch_active(cx);
                }
            },
        );
        let s = self.pred_slot_mut(is_b);
        (*s.floor, *s.per_class, *s.pending) = (floor, per_class, true);
        if s.pred_for.as_ref() != Some(&key) {
            (*s.pred, *s.meta) = (Load::Loading, None);
            self.clear_stage_hover(is_b);
        }
    }

    pub(super) fn finish_stage_predict(
        &mut self,
        is_b: bool,
        seq: u64,
        key: (u64, String),
        meta: Option<PlayPredMeta>,
        r: ApiResult<PredictResponse>,
    ) {
        if !is_b {
            self.note_unreachable(&r);
        }
        if seq != if is_b { self.play_compare.pred_b_seq } else { self.play_pred_seq } {
            return;
        }
        if is_b {
            self.note_unreachable(&r);
        }
        let r = r.map(|mut p| {
            normalize_box_names(&mut p);
            p
        });
        let ok_meta = r.is_ok().then_some(meta).flatten();
        if !is_b {
            self.sync_stage_pred_to_batch(ok_meta.as_ref(), &r);
        }
        let s = self.pred_slot_mut(is_b);
        (*s.meta, *s.pred, *s.pred_for, *s.pending, *s.dim) = (ok_meta, r.into(), Some(key), false, false);
        self.clear_stage_hover(is_b);
    }

    pub(crate) fn note_unreachable<T>(&mut self, r: &ApiResult<T>) {
        if let Err(e) = r
            && e.code == "server_unreachable"
        {
            self.store.note_reachability(Some(e));
        }
    }

    pub(crate) fn run_stage_predict(&mut self, cx: &mut Context<Self>) {
        self.run_predict(cx);
        if self.play_compare.enabled {
            self.run_predict_b(cx);
        }
    }

    pub(super) fn clear_all_play_hover(&mut self) {
        self.clear_play_hover();
        self.play_compare.clear_hover();
    }

    /// Installs a cached or completed Model A prediction onto the stage with its metadata.
    pub(super) fn apply_pred_a_ready(&mut self, pred: PredictResponse, meta: PlayPredMeta) {
        let key = (self.play_image_gen, meta.model_id.clone());
        let s = self.pred_slot_mut(false);
        (*s.pred, *s.pending, *s.dim, *s.pred_for) = (Load::Ready(pred), false, false, Some(key));
        (*s.floor, *s.per_class, *s.meta) = (meta.floor, meta.per_class_conf.clone(), Some(meta));
        self.clear_play_hover();
    }

    /// Reruns Model A and/or Model B when their fetched thresholds no longer match current settings.
    pub(super) fn rerun_stale_thresholds(&mut self, cx: &mut Context<Self>) {
        if !thresholds_match(
            &self.play_fetched_per_class,
            self.play_fetched_floor,
            self.play_conf,
            &self.play_thresholds.per_class,
        ) {
            self.run_predict(cx);
        }
        if self.play_compare.enabled && self.pred_b_thresholds_stale() {
            self.run_predict_b(cx);
        }
    }

    /// Checks whether an `OpenRequest` can open (its page model still exists and inference is allowed).
    pub(super) fn check_open_request(
        &mut self,
        req: &OpenRequest,
        single: bool,
        cx: &mut Context<Self>,
    ) -> bool {
        if let Some((id, name)) = &req.model
            && self.store.models.ready().is_some_and(|m| !m.iter().any(|m| m.id == *id))
        {
            let title = if single { "The image was not opened" } else { "The batch was not opened" };
            self.toast(
                Tone::Neutral,
                title,
                Some(format!("Model {name} is no longer available.").into()),
                cx,
            );
            return false;
        }
        if let Some(why) = self.open_image_blocked() {
            let title = if single { "Can't open an image yet" } else { "Can't open images yet" };
            self.toast(Tone::Neutral, title, Some(why.into()), cx);
            return false;
        }
        true
    }

    fn switch_play_model(&mut self, id: String, reset_batch: bool) {
        if self.play_model.as_deref() != Some(id.as_str()) {
            let prev_classes = self.play_shown_model().map(|m| m.classes.clone());
            self.play_class = None;
            self.play_profile.clear();
            self.remap_play_thresholds_for_model(prev_classes, Some(id.as_str()));
            if reset_batch {
                self.clear_play_hover();
                self.invalidate_play_batch();
                self.play_batch.load_gen += 1;
            }
        }
        self.play_model_run = self.store.model(&id).and_then(|m| m.run_id.clone());
        self.play_model = Some(id);
    }

    /// Applies the optional contextual model from an `OpenRequest`.
    pub(super) fn apply_open_request_model(&mut self, model: Option<(String, String)>) {
        if let Some((id, _)) = model {
            self.switch_play_model(id, false);
        }
    }

    /// Shared file/folder prompt helper for Playground image & folder picking.
    pub(super) fn prompt_play_paths(
        &mut self,
        options: folo_ui::PathPromptOptions,
        blocked_title: &'static str,
        window: &mut Window,
        cx: &mut Context<Self>,
        on_paths: impl FnOnce(&mut Self, Vec<PathBuf>, OpenRequest, &mut Window, &mut Context<Self>) + 'static,
    ) {
        if let Some(why) = self.open_image_blocked() {
            return self.toast(Tone::Neutral, blocked_title, Some(why.into()), cx);
        }
        let (req, handle, rx) = (self.open_request(), window.window_handle(), cx.prompt_for_paths(options));
        cx.spawn(async move |this, cx| {
            if let Some(paths) = super::playground_batch::picked_paths(&this, rx.await, cx) {
                handle
                    .update(cx, |_, window, cx| {
                        this.update(cx, |this, cx| on_paths(this, paths, req, window, cx))
                    })
                    .ok();
            }
        })
        .detach();
    }

    /// Chooses a dataset image for the Playground, superseding any earlier open/drop request.
    pub fn play_dataset_image(&mut self, dataset: &str, image_id: &str, cx: &mut Context<Self>) {
        self.play_open_seq += 1;
        self.clear_play_batch();
        self.load_play_dataset_image(dataset, image_id, cx);
    }

    pub(super) fn dataset_image_label(
        &self,
        dataset: &str,
        image_id: &str,
        file: Option<&str>,
    ) -> SharedString {
        format!(
            "{} / {}",
            self.store.dataset_name(dataset),
            file.filter(|f| !f.is_empty()).unwrap_or(image_id)
        )
        .into()
    }

    pub(super) fn retry_failed_thumb(&mut self, thumb: &ImgKey) {
        if self.store.images_px.failed(thumb) {
            self.store.images_px.retry(thumb);
        }
    }

    fn load_play_dataset_image(&mut self, dataset: &str, image_id: &str, cx: &mut Context<Self>) {
        let (d, i) = (dataset.to_string(), image_id.to_string());
        let file = self.store.images.get(dataset).and_then(|l| l.ready()).and_then(|list| {
            list.iter().find(|m| m.id == image_id).map(|m| crate::screens::datasets::file_name(&m.file))
        });
        let name = self.dataset_image_label(dataset, image_id, file);
        self.play_load_seq += 1;
        let seq = self.play_load_seq;
        self.play_loading = Some(Some((d.clone(), i.clone())));
        let thumb = ImgKey { dataset: d.clone(), image: i.clone(), kind: ImgKind::Thumb };
        self.fetch(
            cx,
            move |api| fetch_dataset_play_image(api, d, i, name, None),
            move |this, r, cx| {
                if seq != this.play_load_seq {
                    return;
                }
                this.play_loading = None;
                match r {
                    Ok(img) => {
                        this.retry_failed_thumb(&thumb);
                        this.set_play_image(img, cx);
                    }
                    Err(e) => {
                        this.toast(Tone::Danger, "Could not open the image", Some(e.message.into()), cx)
                    }
                }
            },
        );
    }

    pub fn play_zoom_by(&mut self, f: f32, cx: &mut Context<Self>) {
        (self.play_zoom, self.play_pan) = crate::viz::zoom_step(self.play_zoom, self.play_pan, f);
        self.play_drag = None;
        cx.notify();
    }

    fn reset_stage(&mut self, next: Option<PlayImage>) -> Option<Arc<folo_ui::RenderImage>> {
        self.play_profile.clear();
        self.play_image_gen += 1;
        let old = std::mem::replace(&mut self.play_image, next).map(|p| p.image);
        self.clear_play_hover();
        self.clear_play_pred_b();
        (self.play_zoom, self.play_pan, self.play_drag) = (1.0, (0., 0.), None);
        old
    }

    /// Puts a new image on the Playground stage and starts inference.
    pub(super) fn set_play_image(&mut self, img: PlayImage, cx: &mut Context<Self>) {
        if let Some(old) = self.reset_stage(Some(img)) {
            cx.drop_image(old, None);
        }
        self.clear_stage_pred(false);
        self.run_stage_predict(cx);
    }

    /// Puts a batch image on the stage reusing its already-fresh Model A prediction.
    pub(super) fn set_play_image_with_cached_pred(
        &mut self,
        img: PlayImage,
        res: crate::screens::playground::BatchItemResult,
        cx: &mut Context<Self>,
    ) {
        self.play_pred_seq += 1;
        let _ = crate::local::Ticket::take(&self.play_line);
        if let Some(old) = self.reset_stage(Some(img)) {
            cx.drop_image(old, None);
        }
        let meta = batch_item_meta(self.play_image_gen, &res);
        self.apply_pred_a_ready(res.pred, meta);
        if self.play_compare.enabled {
            self.run_predict_b(cx);
        }
    }

    /// Invalidates any Playground batch/stage image belonging to `dataset` whose files changed.
    pub(super) fn forget_play_dataset(
        &mut self,
        dataset: &str,
        cx: &mut Context<Self>,
    ) -> Option<Arc<folo_ui::RenderImage>> {
        self.play_batch.load_gen += 1;
        if self.play_batch.items.iter().any(|it| {
            matches!(&it.source, crate::screens::playground::PlayBatchSource::Dataset { dataset_id, .. } if dataset_id == dataset)
        }) {
            self.clear_play_batch();
        }
        let shown = self.play_image.as_ref().and_then(|p| match &p.input {
            PredictInput::Dataset { dataset_id, image_id } if dataset_id == dataset => Some(image_id.clone()),
            _ => None,
        });
        let dropped = shown.as_ref().and_then(|_| {
            self.play_pred_seq += 1;
            self.clear_stage_pred(false);
            self.reset_stage(None)
        });
        let again = match &self.play_loading {
            Some(Some((d, i))) if d == dataset => Some(i.clone()),
            Some(_) => None,
            None => shown,
        };
        if let Some(image) = again {
            self.load_play_dataset_image(dataset, &image, cx);
        }
        dropped
    }

    /// Chooses where Playground runs the model, and reruns it there.
    pub fn set_play_target(&mut self, target: Option<crate::local::Target>, cx: &mut Context<Self>) {
        if self.play_target == target {
            return;
        }
        self.play_target = target;
        self.reconcile_play_preset();
        self.play_profile.clear();
        if self.play_inference_unavailable().is_some() && self.play_inference.active().is_some() {
            self.play_inference.standard();
            self.refresh_play_inference(cx);
            return;
        }
        self.invalidate_play_batch();
        for is_b in [false, true] {
            if is_b && !self.play_compare.enabled {
                continue;
            }
            let ready = matches!(self.pred_slot_mut(is_b).pred, Load::Ready(_));
            if ready {
                *self.pred_slot_mut(is_b).dim = true;
                self.start_stage_predict(is_b, cx);
            } else {
                self.rerun_stage_predict(is_b, cx);
            }
        }
    }

    /// A change to the inference method affects every cached box, including a hidden comparison.
    pub(crate) fn refresh_play_inference(&mut self, cx: &mut Context<Self>) {
        self.invalidate_play_batch();
        self.play_pred_seq += 1;
        self.play_compare.pred_b_seq += 1;
        self.clear_stage_pred(false);
        self.clear_stage_pred(true);
        self.clear_all_play_hover();
        self.run_stage_predict(cx);
    }

    /// Returns the validation dataset offered for the active Playground model.
    pub fn play_sample_dataset(&self) -> Option<String> {
        let (model, datasets) = (self.play_shown_model()?, self.store.datasets.ready()?);
        let of_run = model.run_id.as_ref().and_then(|r| self.store.run(r)).map(|r| &r.config.dataset_id);
        of_run
            .and_then(|id| datasets.iter().find(|d| d.id == *id && d.splits.val > 0))
            .or_else(|| datasets.iter().find(|d| d.classes == model.classes && d.splits.val > 0))
            .map(|d| d.id.clone())
    }

    /// Probes for a local inference GPU once off the UI thread.
    pub fn probe_local_gpu(&mut self, cx: &mut Context<Self>) {
        if !matches!(self.local_gpu, Load::Idle) || !self.store.api.local_inference() {
            return;
        }
        self.local_gpu = Load::Loading;
        self.spawn_bg(cx, crate::local::gpu, |this, r, cx| {
            this.local_gpu = match r {
                Ok((_, name)) => Load::Ready(name),
                Err(e) => Load::Failed(ApiError::new("no_gpu", e)),
            };
            cx.notify();
        });
    }

    /// Updates Playground's active model without triggering prediction yet.
    pub(super) fn select_play_model(&mut self, id: String) {
        self.play_open_seq += 1;
        self.switch_play_model(id, true);
    }

    /// Selects Playground model `id` and runs inference on the staged image.
    pub fn pick_play_model(&mut self, id: String, cx: &mut Context<Self>) {
        self.select_play_model(id);
        self.run_predict(cx);
        if self.play_compare.enabled && self.play_image.is_some() && self.pred_b_needs_rerun() {
            self.run_predict_b(cx);
        }
    }

    pub(super) fn play_model_ref(&self, is_b: bool) -> Option<&Model> {
        let id = if is_b { self.play_compare.model_b.as_deref() } else { self.play_model.as_deref() };
        self.store.model(id?)
    }

    pub(super) fn play_model_name(&self, is_b: bool) -> &str {
        self.play_model_ref(is_b)
            .map(|m| m.name.as_str())
            .or(if is_b { self.play_compare.model_b.as_deref() } else { self.play_model.as_deref() })
            .unwrap_or(if is_b { "model-b" } else { "model-a" })
    }

    pub fn play_shown_model(&self) -> Option<&Model> {
        self.play_model_ref(false)
    }

    pub(super) fn play_a_e2e(&self) -> bool {
        self.play_model_ref(false).is_some_and(|m| self.model_e2e(m))
    }

    pub(super) fn play_b_e2e(&self) -> bool {
        self.play_model_ref(true).is_some_and(|m| self.model_e2e(m))
    }

    pub(super) fn drop_play_models_for_run(&mut self, run: &str, made: &[String]) {
        let made_by =
            |m: Option<&String>, r: Option<&str>| m.is_some_and(|id| made.contains(id)) || r == Some(run);
        if made_by(self.play_model.as_ref(), self.play_model_run.as_deref()) {
            let name = self.play_model.as_ref().and_then(|m| self.deleted.get(m)).cloned();
            self.drop_play_model(name);
        }
        if made_by(self.play_compare.model_b.as_ref(), self.play_compare.model_b_run.as_deref()) {
            let name = self.play_compare.model_b.as_ref().and_then(|m| self.deleted.get(m)).cloned();
            self.drop_play_model_b(name);
        }
    }

    pub(super) fn toast_deleted_model(&mut self, gone: Option<String>, body: String, cx: &mut Context<Self>) {
        if let Some(gone) = gone.filter(|_| self.play_image.is_some() || self.route == Route::Playground) {
            self.toast(Tone::Neutral, format!("{gone} was deleted"), Some(body.into()), cx);
        }
    }

    /// If `id` is no longer in the ready model list, returns its display name (from `deleted` or id).
    pub(super) fn missing_play_model_name(&self, id: &Option<String>) -> Option<String> {
        let models = self.store.models.ready()?;
        let id = id.as_ref().filter(|id| !models.iter().any(|m| m.id == **id))?;
        Some(self.deleted.get(id).cloned().unwrap_or_else(|| id.clone()))
    }

    /// Reconciles Model A (and Model B) against the current model catalog after loads or deletes.
    pub(super) fn reconcile_play_model(&mut self, cx: &mut Context<Self>) {
        if self.store.models.ready().is_none() {
            return;
        }
        if let Some(name) = self.missing_play_model_name(&self.play_model) {
            self.drop_play_model(Some(name));
        }
        if self.play_model.is_none() {
            let best = self.store.best_model(None).map(|m| (m.id.clone(), m.name.clone(), m.run_id.clone()));
            let body = best.as_ref().map_or_else(
                || "No other model is left: train one first.".to_string(),
                |(_, next, _)| format!("Playground now uses {next}."),
            );
            let gone = self.play_model_gone.take();
            self.toast_deleted_model(gone, body, cx);
            if let Some((id, _, run)) = best {
                (self.play_model, self.play_model_run) = (Some(id), run);
                self.run_predict(cx);
            }
        }
        self.reconcile_play_model_b(cx);
    }

    /// Drops Model A and cancels its in-flight predictions and per-class threshold state.
    pub(super) fn drop_play_model(&mut self, name: Option<String>) {
        (self.play_model, self.play_model_run, self.play_model_gone, self.play_class) =
            (None, None, name, None);
        self.invalidate_play_batch();
        self.play_pred_seq += 1;
        self.clear_stage_pred(false);
        self.clear_play_hover();
        self.play_thresholds.per_class.clear();
        self.play_thresholds.forget_model_cutoffs();
        self.play_thresholds.clear_feedback();
        self.play_profile.clear();
        self.play_fetched_per_class.clear();
        self.play_thresh_import_seq += 1;
    }

    /// Reruns Model A from scratch, showing Loading meanwhile.
    pub fn rerun_predict(&mut self, cx: &mut Context<Self>) {
        self.rerun_stage_predict(false, cx);
    }

    pub(crate) fn clear_play_hover(&mut self) {
        (self.play_hover, self.play_hover_from_stage) = (None, false);
    }

    pub(crate) fn is_play_image_loading(&self) -> bool {
        self.play_loading.is_some()
    }

    /// Sets the global confidence threshold, invalidating mismatched batch work and refetching if needed.
    pub fn set_play_conf(&mut self, conf: f32, cx: &mut Context<Self>) {
        let changed = (self.play_conf - conf).abs() > f32::EPSILON;
        self.play_conf = conf;
        self.play_thresholds.model_global = false;
        if changed {
            self.play_thresholds.clear_feedback();
            self.invalidate_for_thresholds_change();
        } else {
            self.clear_all_play_hover();
        }
        if !(changed && self.reconcile_play_batch_active(cx)) {
            self.rerun_stale_thresholds(cx);
        }
    }

    /// Commits a Playground NMS IoU change: invalidates mismatched batch work and reruns predictions.
    pub(crate) fn on_play_iou_changed(&mut self, cx: &mut Context<Self>) {
        if (self.play_iou - self.play_iou_committed).abs() <= 1e-4
            && (self.play_iou_override || self.play_differing_ious() == [None, None])
        {
            return;
        }
        self.play_iou_committed = self.play_iou;
        self.play_iou_override = true;
        let e2e = self.play_a_e2e();
        self.cancel_play_batch();
        if !e2e {
            self.play_batch.invalidate_mismatched_iou(self.play_iou_setting());
        }
        if !self.reconcile_play_batch_active(cx) {
            self.run_stage_predict(cx);
        }
    }

    /// Runs inference for Model A on the staged image (server or local GPU/CPU).
    pub fn run_predict(&mut self, cx: &mut Context<Self>) {
        self.start_stage_predict(false, cx);
    }

    #[cfg(test)]
    pub(super) fn play_pred_answered(&mut self, seq: u64, key: (u64, String), r: ApiResult<PredictResponse>) {
        self.finish_stage_predict(false, seq, key, None, r);
    }

    /// Why Open image cannot run right now.
    pub fn open_image_blocked(&self) -> Option<&'static str> {
        match &self.store.models {
            Load::Failed(_) if self.store.runs.error().is_some() => Some("Not connected"),
            Load::Failed(_) => Some("Models didn't load: retry under Best models"),
            Load::Idle | Load::Loading => Some("Loading models…"),
            Load::Ready(m) if m.is_empty() => Some("Train a model first"),
            Load::Ready(_) => None,
        }
    }

    /// Prompts for one or more local image files to open in Playground.
    pub fn pick_image(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.prompt_play_paths(
            folo_ui::PathPromptOptions {
                files: true,
                directories: false,
                multiple: true,
                prompt: Some("Open images".into()),
            },
            "Can't open an image yet",
            window,
            cx,
            Self::open_play_paths,
        );
    }

    pub(super) fn open_request(&mut self) -> OpenRequest {
        self.play_open_seq += 1;
        let model = self.model_in_context(&self.route).map(|id| {
            let name =
                self.store.model(&id).map(|m| &m.name).or(self.deleted.get(&id)).unwrap_or(&id).clone();
            (id, name)
        });
        OpenRequest { ticket: self.play_open_seq, model }
    }

    pub(super) fn open_play_file(
        &mut self,
        path: PathBuf,
        req: OpenRequest,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if req.ticket != self.play_open_seq {
            return;
        }
        let name: SharedString =
            path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default().into();
        let read =
            cx.background_executor().spawn(async move { read_local_play_image(&path, name, None, true) });
        self.open_decoding(req, read, window, cx);
    }

    pub(super) fn open_decoding(
        &mut self,
        req: OpenRequest,
        read: impl std::future::Future<Output = ApiResult<PlayImage>> + 'static,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.play_load_seq += 1;
        let (seq, handle) = (self.play_load_seq, window.window_handle());
        self.play_loading = Some(None);
        cx.spawn(async move |this, cx| {
            let r = read.await;
            handle
                .update(cx, |_, window, cx| {
                    this.update(cx, |this, cx| {
                        if seq == this.play_load_seq {
                            this.play_loading = None;
                            this.open_answered(req, r, window, cx);
                        }
                        cx.notify();
                    })
                })
                .ok();
        })
        .detach();
    }

    fn open_answered(
        &mut self,
        req: OpenRequest,
        image: ApiResult<PlayImage>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if req.ticket != self.play_open_seq {
            return;
        }
        let image = match image {
            Ok(image) => image,
            Err(e) => return self.toast_api_err(e, cx),
        };
        if !self.check_open_request(&req, true, cx) {
            return;
        }
        self.navigate(Route::Playground, window, cx);
        self.apply_open_request_model(req.model);
        self.clear_play_batch();
        self.set_play_image(image, cx);
    }

    pub(super) fn model_in_context(&self, route: &Route) -> Option<String> {
        match route {
            Route::Model(id) => Some(id.clone()),
            Route::Run(id) => self
                .store
                .run(id)
                .filter(|r| matches!(r.status, RunStatus::Completed | RunStatus::Stopped))?
                .model_id
                .clone(),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{undecodable, upright_render};

    #[test]
    fn a_damaged_png_is_called_damaged_not_an_unsupported_format() {
        let mut cut = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
        cut.extend([0u8; 5]);
        assert!(upright_render(&cut).is_none());
        let e = undecodable("cut.png", &cut);
        assert_eq!(
            (e.message.as_str(), e.hint.as_deref()),
            ("cut.png could not be decoded", Some("The file may be truncated or damaged."))
        );
        for head in [&b"\xff\xd8\xff\xe0"[..], b"BM\0\0", b"RIFF\0\0\0\0WEBPVP8 "] {
            assert_eq!(undecodable("x", head).code, "decode_failed", "{head:?}");
        }
        for other in [&b"GIF89a"[..], b"hello", b"", b"RIFF\0\0\0\0WAVE"] {
            let e = undecodable("notes.txt", other);
            assert_eq!(
                (e.message.as_str(), e.hint.as_deref()),
                ("notes.txt is not an image FOLO can read", Some("Use a JPEG, PNG, BMP or WebP file."))
            );
        }
    }
}
