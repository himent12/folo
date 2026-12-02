//! Playground multi-image / folder batch loading, navigation, sequential Run All, and Batch export.

use std::path::PathBuf;
use std::sync::Arc;

use folo_ui::{Context, Window};

use crate::api::*;
use crate::screens::playground::{
    BatchItemResult, BatchItemStatus, BatchQaFilter, MAX_BATCH_FILES, PlayBatchItem, PlayBatchSource,
    PlayPredMeta, bytes_fingerprint, disambiguate_file_labels, is_supported_image_ext, pick_val_samples,
    scan_image_folder,
};
use crate::store::{ImgKey, ImgKind, decode_upright};
use crate::ui::*;

use super::playground::{
    OpenRequest, batch_item_meta, execute_predict, fetch_dataset_play_image, normalize_box_names,
    read_local_play_image,
};
use super::{FoloApp, PlayImage, Route};

type BatchInput = (PredictInput, Option<(u32, u32)>, Option<u64>);

fn prepare_batch_input(
    api: &dyn Backend,
    source: PlayBatchSource,
    name: String,
    local: bool,
) -> ApiResult<BatchInput> {
    match source {
        PlayBatchSource::File(path) => {
            let bytes = std::fs::read(&path)
                .map_err(|e| ApiError::new("read_failed", format!("Could not read {name}: {e}")))?;
            let hash = bytes_fingerprint(&bytes);
            let dims = decode_upright(&bytes)
                .ok_or_else(|| ApiError::new("decode_failed", format!("{name} could not be decoded")))?
                .dimensions();
            Ok((PredictInput::File { name, bytes: Arc::new(bytes) }, Some(dims), Some(hash)))
        }
        PlayBatchSource::Dataset { dataset_id, image_id } if local => {
            Ok(match api.image(&dataset_id, &image_id, None)? {
                ImageData::Encoded(bytes) => {
                    let dims = decode_upright(&bytes).map(|im| im.dimensions());
                    (PredictInput::File { name, bytes: Arc::new(bytes) }, dims, None)
                }
                ImageData::Rgba { width, height, .. } => {
                    (PredictInput::Dataset { dataset_id, image_id }, Some((width, height)), None)
                }
            })
        }
        PlayBatchSource::Dataset { dataset_id, image_id } => {
            Ok((PredictInput::Dataset { dataset_id, image_id }, None, None))
        }
    }
}

/// Collects all paths from a multi-file or folder picker; `None` when cancelled.
pub(super) fn picked_paths(
    this: &folo_ui::WeakEntity<FoloApp>,
    answer: Result<anyhow::Result<Option<Vec<PathBuf>>>, folo_ui::oneshot::Canceled>,
    cx: &mut folo_ui::AsyncApp,
) -> Option<Vec<PathBuf>> {
    super::actions::picked_dialog(this, answer, "The file dialog didn't open", cx).filter(|v| !v.is_empty())
}

impl FoloApp {
    /// Prompts for a folder of images to load into Playground as a batch.
    pub fn pick_play_folder(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.prompt_play_paths(
            folo_ui::PathPromptOptions {
                files: false,
                directories: true,
                multiple: false,
                prompt: Some("Open folder".into()),
            },
            "Can't open a folder yet",
            window,
            cx,
            |this, paths, req, window, cx| {
                if let Some(dir) = paths.into_iter().next() {
                    this.open_play_folder(dir, req, window, cx);
                }
            },
        );
    }

    fn scan_and_apply_batch(
        &mut self,
        req: OpenRequest,
        empty_title: &'static str,
        scan: impl FnOnce() -> ApiResult<(Vec<PathBuf>, usize)> + Send + 'static,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.play_batch.load_gen += 1;
        let (load_gen, handle) = (self.play_batch.load_gen, window.window_handle());
        cx.spawn(async move |this, cx| {
            let scanned = cx.background_executor().spawn(async move { scan() }).await;
            handle
                .update(cx, |_, window, cx| {
                    this.update(cx, |this, cx| {
                        if this.play_batch.load_gen != load_gen || req.ticket != this.play_open_seq {
                            return;
                        }
                        match scanned {
                            Ok((paths, truncated)) if !paths.is_empty() => {
                                this.apply_file_batch(paths, truncated, req, window, cx)
                            }
                            Ok(_) => this.toast(
                                Tone::Neutral,
                                empty_title,
                                Some(format!("Use {} files.", super::IMAGE_FORMATS).into()),
                                cx,
                            ),
                            Err(e) => this.toast_api_err(e, cx),
                        }
                    })
                })
                .ok();
        })
        .detach();
    }

    /// Scans `dir` off the UI thread and loads its supported images into Playground.
    pub(super) fn open_play_folder(
        &mut self,
        dir: PathBuf,
        req: OpenRequest,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if req.ticket == self.play_open_seq {
            self.scan_and_apply_batch(
                req,
                "No supported images in that folder",
                move || scan_image_folder(&dir),
                window,
                cx,
            );
        }
    }

    /// Opens picked/dropped files or folders in Playground (single image, folder scan, or batch).
    pub(super) fn open_play_paths(
        &mut self,
        paths: Vec<PathBuf>,
        req: OpenRequest,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if paths.is_empty() || req.ticket != self.play_open_seq {
            return;
        }
        if paths.len() == 1 {
            let p = paths.into_iter().next().unwrap();
            return if p.is_dir() {
                self.open_play_folder(p, req, window, cx)
            } else {
                self.open_play_file(p, req, window, cx)
            };
        }
        if paths.iter().any(|p| p.is_dir()) {
            return self.scan_and_apply_batch(
                req,
                "No supported images found",
                move || {
                    let (mut out, mut truncated) = (Vec::new(), 0usize);
                    for p in paths {
                        if p.is_dir() {
                            if let Ok((dir_paths, t)) = scan_image_folder(&p) {
                                out.extend(dir_paths);
                                truncated += t;
                            }
                        } else if is_supported_image_ext(&p) {
                            out.push(p);
                        }
                    }
                    if out.len() > MAX_BATCH_FILES {
                        truncated += out.len() - MAX_BATCH_FILES;
                        out.truncate(MAX_BATCH_FILES);
                    }
                    Ok((out, truncated))
                },
                window,
                cx,
            );
        }
        self.apply_file_batch(paths, 0, req, window, cx);
    }

    fn apply_file_batch(
        &mut self,
        paths: Vec<PathBuf>,
        extra_truncated: usize,
        req: OpenRequest,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if paths.is_empty() || req.ticket != self.play_open_seq {
            return;
        }
        if paths.len() == 1 {
            return self.open_play_file(paths.into_iter().next().unwrap(), req, window, cx);
        }
        let (mut supported, mut rejected) = (paths, 0usize);
        supported.retain(|p| {
            if is_supported_image_ext(p) {
                true
            } else {
                rejected += 1;
                false
            }
        });
        if supported.is_empty() {
            return self.toast(
                Tone::Neutral,
                "No supported images selected",
                Some(format!("Use {} files.", super::IMAGE_FORMATS).into()),
                cx,
            );
        }
        let single = supported.len() == 1;
        if !self.check_open_request(&req, single, cx) {
            return;
        }
        if rejected > 0 {
            self.toast(
                Tone::Info,
                format!("Skipped {}", counted(rejected as u64, "unsupported file", "unsupported files")),
                Some(format!("Supported: {}.", super::IMAGE_FORMATS).into()),
                cx,
            );
        }
        if single {
            return self.open_play_file(supported.into_iter().next().unwrap(), req, window, cx);
        }
        let mut truncated = extra_truncated;
        if supported.len() > MAX_BATCH_FILES {
            truncated += supported.len() - MAX_BATCH_FILES;
            supported.truncate(MAX_BATCH_FILES);
        }
        if truncated > 0 {
            self.toast(
                Tone::Info,
                format!("Loaded first {MAX_BATCH_FILES} images"),
                Some(format!("{} additional images were skipped.", int(truncated as u64)).into()),
                cx,
            );
        }
        self.navigate(Route::Playground, window, cx);
        self.apply_open_request_model(req.model);
        let labels = disambiguate_file_labels(&supported);
        let items = supported
            .into_iter()
            .zip(labels)
            .map(|(p, name)| PlayBatchItem {
                name,
                source: PlayBatchSource::File(p),
                status: BatchItemStatus::Pending,
            })
            .collect();
        self.install_play_batch(items, cx);
    }

    /// Loads up to 6 validation images from the active sample dataset as a Playground batch.
    pub fn load_play_demo_batch(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(why) = self.open_image_blocked() {
            return self.toast(Tone::Neutral, "Can't load a batch yet", Some(why.into()), cx);
        }
        let Some(ds_id) = self.play_sample_dataset() else {
            return self.toast(
                Tone::Neutral,
                "No validation samples available",
                Some("Select a model with a matching dataset, or pick local images/folders.".into()),
                cx,
            );
        };
        self.navigate(Route::Playground, window, cx);
        if let Some(imgs) = self.store.images.get(&ds_id).and_then(|l| l.ready()).cloned() {
            return self.install_dataset_batch(&ds_id, &imgs, cx);
        }
        self.play_batch.load_gen += 1;
        let (load_gen, ds_req) = (self.play_batch.load_gen, ds_id.clone());
        self.fetch(
            cx,
            move |api| {
                api.images(
                    &ds_req,
                    &ImageQuery { split: Some(Split::Val), offset: 0, limit: 24, class: None },
                )
            },
            move |this, r, cx| {
                if this.play_batch.load_gen != load_gen {
                    return;
                }
                match r {
                    Ok(page) => this.install_dataset_batch(&ds_id, &page.images, cx),
                    Err(e) => {
                        this.toast(Tone::Danger, "Could not load batch samples", Some(e.message.into()), cx)
                    }
                }
            },
        );
    }

    fn install_dataset_batch(&mut self, ds_id: &str, imgs: &[ImageInfo], cx: &mut Context<Self>) {
        let samples = pick_val_samples(imgs, 6);
        if samples.len() < 2 {
            return self.toast(
                Tone::Neutral,
                "Need at least 2 validation images for a batch",
                Some("Pick multiple local images or open a folder instead.".into()),
                cx,
            );
        }
        let items = samples
            .into_iter()
            .map(|m| PlayBatchItem {
                name: self.dataset_image_label(
                    ds_id,
                    &m.id,
                    Some(crate::screens::datasets::file_name(&m.file)),
                ),
                source: PlayBatchSource::Dataset { dataset_id: ds_id.to_string(), image_id: m.id },
                status: BatchItemStatus::Pending,
            })
            .collect();
        self.install_play_batch(items, cx);
    }

    pub(crate) fn install_play_batch(&mut self, items: Vec<PlayBatchItem>, cx: &mut Context<Self>) {
        self.play_batch.clear();
        (self.play_batch.items, self.play_batch.active) = (items, 0);
        self.load_active_batch_item(cx);
        cx.notify();
    }

    pub fn cancel_play_batch(&mut self) {
        self.play_batch.cancel();
    }

    pub fn clear_play_batch(&mut self) {
        self.play_batch.clear();
    }

    pub(super) fn invalidate_play_batch(&mut self) {
        self.play_batch.cancel();
        self.play_batch.qa_filter = BatchQaFilter::All;
        let active = self.play_batch.active;
        let unstaged_fail = (self.play_image.as_ref().and_then(|i| i.batch_ref)
            != Some((self.play_batch.batch_id, active)))
        .then(|| {
            self.play_batch.items.get(active).and_then(|it| match &it.status {
                BatchItemStatus::Failed(msg) => Some(msg.clone()),
                _ => None,
            })
        })
        .flatten();
        self.play_batch.invalidate_results();
        if let (Some(msg), Some(slot)) = (unstaged_fail, self.play_batch.items.get_mut(active)) {
            slot.status = BatchItemStatus::Failed(msg);
        }
    }

    /// Selects item `idx` in the batch filmstrip and stages it on Playground.
    pub fn select_play_batch_item(&mut self, idx: usize, cx: &mut Context<Self>) {
        if idx >= self.play_batch.items.len() {
            return;
        }
        let already_staged = self.play_image.as_ref().and_then(|i| i.batch_ref)
            == Some((self.play_batch.batch_id, idx))
            && !matches!(self.play_batch.items[idx].status, BatchItemStatus::Failed(_));
        if self.play_batch.active == idx && already_staged {
            return;
        }
        self.play_batch.active = idx;
        self.load_active_batch_item(cx);
        cx.notify();
    }

    /// Keeps the staged batch item inside the active QA filter; returns `true` if switched.
    pub(crate) fn reconcile_play_batch_active(&mut self, cx: &mut Context<Self>) -> bool {
        if !self.play_batch.is_active() || self.play_batch.qa_filter == BatchQaFilter::All {
            return false;
        }
        let filtered = self.play_batch_filtered_indices();
        if filtered.is_empty() || filtered.contains(&self.play_batch.active) {
            return false;
        }
        let next = filtered.iter().copied().find(|&i| i > self.play_batch.active).unwrap_or(filtered[0]);
        self.select_play_batch_item(next, cx);
        true
    }

    pub fn set_play_batch_qa_filter(&mut self, filter: BatchQaFilter, cx: &mut Context<Self>) {
        self.play_batch.qa_filter = filter;
        if matches!(filter, BatchQaFilter::ByClass(_)) {
            self.play_class = None;
        }
        self.clear_play_hover();
        self.play_compare.clear_hover();
        if !self.reconcile_play_batch_active(cx) {
            cx.notify();
        }
    }

    pub fn step_play_batch(&mut self, delta: i32, cx: &mut Context<Self>) {
        if self.play_batch.items.len() < 2 {
            return;
        }
        let filtered = self.play_batch_filtered_indices();
        if let Some(next) = self.play_batch.next_filtered_index(&filtered, delta) {
            self.select_play_batch_item(next, cx);
        }
    }

    fn batch_fresh_result(&self, idx: usize, model_id: &str, e2e: bool) -> Option<&BatchItemResult> {
        self.play_batch.fresh_result(
            idx,
            model_id,
            self.play_iou,
            self.play_target,
            self.play_conf,
            &self.play_thresholds.per_class,
            e2e,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_batch_item_load(
        &mut self,
        seq: u64,
        batch_id: u64,
        idx: usize,
        thumb: Option<ImgKey>,
        r: ApiResult<PlayImage>,
        dataset_err_title: bool,
        cx: &mut Context<Self>,
    ) {
        if seq != self.play_load_seq || batch_id != self.play_batch.batch_id {
            if seq == self.play_load_seq {
                self.play_loading = None;
            }
            if let Ok(img) = r {
                cx.drop_image(img.image, None);
            }
            return;
        }
        self.play_loading = None;
        match r {
            Ok(img) => {
                if let Some(thumb) = thumb {
                    self.retry_failed_thumb(&thumb);
                }
                self.stage_batch_image(batch_id, idx, img, cx);
            }
            Err(e) => {
                if let Some(slot) = self.play_batch.items.get_mut(idx) {
                    slot.status = BatchItemStatus::Failed(e.message.clone());
                }
                if dataset_err_title {
                    self.toast(Tone::Danger, "Could not open the image", Some(e.message.into()), cx);
                } else {
                    self.toast_api_err(e, cx);
                }
            }
        }
    }

    fn load_active_batch_item(&mut self, cx: &mut Context<Self>) {
        let idx = self.play_batch.active;
        let Some(item) = self.play_batch.items.get(idx).cloned() else { return };
        self.play_load_seq += 1;
        let (seq, batch_id, name) = (self.play_load_seq, self.play_batch.batch_id, item.name);
        match item.source {
            PlayBatchSource::Dataset { dataset_id, image_id } => {
                let thumb =
                    ImgKey { dataset: dataset_id.clone(), image: image_id.clone(), kind: ImgKind::Thumb };
                self.play_loading = Some(Some((dataset_id.clone(), image_id.clone())));
                self.fetch(
                    cx,
                    move |api| {
                        fetch_dataset_play_image(api, dataset_id, image_id, name, Some((batch_id, idx)))
                    },
                    move |this, r, cx| {
                        this.finish_batch_item_load(seq, batch_id, idx, Some(thumb), r, true, cx)
                    },
                );
            }
            PlayBatchSource::File(path) => {
                self.play_loading = Some(None);
                let read = cx
                    .background_executor()
                    .spawn(async move { read_local_play_image(&path, name, Some((batch_id, idx)), false) });
                cx.spawn(async move |this, cx| {
                    let r = read.await;
                    this.update(cx, |this, cx| {
                        this.finish_batch_item_load(seq, batch_id, idx, None, r, false, cx);
                        cx.notify();
                    })
                    .ok();
                })
                .detach();
            }
        }
    }

    fn stage_batch_image(&mut self, batch_id: u64, idx: usize, img: PlayImage, cx: &mut Context<Self>) {
        if self.play_batch.batch_id != batch_id
            || self.play_batch.active != idx
            || idx >= self.play_batch.items.len()
        {
            return cx.drop_image(img.image, None);
        }
        let (img_hash, e2e) = (img.content_hash(), self.play_a_e2e());
        let cached = self
            .play_model
            .as_deref()
            .and_then(|m| self.batch_fresh_result(idx, m, e2e).filter(|res| res.content_hash == img_hash))
            .cloned();
        if let Some(res) = cached {
            self.set_play_image_with_cached_pred(img, res, cx);
        } else {
            if matches!(self.play_batch.items[idx].status, BatchItemStatus::Failed(_)) {
                self.play_batch.items[idx].status = BatchItemStatus::Pending;
            }
            self.set_play_image(img, cx);
        }
    }

    pub(super) fn sync_stage_pred_to_batch(
        &mut self,
        meta: Option<&PlayPredMeta>,
        r: &ApiResult<PredictResponse>,
    ) {
        if !self.play_batch.is_active() {
            return;
        }
        let Some(img) = self.play_image.as_ref() else { return };
        let Some((_, idx)) = img.batch_ref.filter(|(b, _)| *b == self.play_batch.batch_id) else { return };
        let (content_hash, width, height) = (img.content_hash(), img.width, img.height);
        let Some(item) = self.play_batch.items.get_mut(idx) else { return };
        match (r, meta) {
            (Ok(pred), Some(meta)) => {
                item.status = BatchItemStatus::Done(BatchItemResult {
                    pred: pred.clone(),
                    width,
                    height,
                    model_id: meta.model_id.clone(),
                    iou_bits: meta.iou_bits,
                    target: meta.target,
                    floor: meta.floor,
                    per_class_conf: meta.per_class_conf.clone(),
                    content_hash,
                });
            }
            (Err(e), _) => item.status = BatchItemStatus::Failed(e.message.clone()),
            _ => {}
        }
    }

    /// Starts sequential Run All across pending/failed/stale items (or every item if `force_rerun`).
    pub fn start_play_batch(&mut self, force_rerun: bool, cx: &mut Context<Self>) {
        if !self.play_batch.is_active() {
            return;
        }
        let Some(model_id) = self.play_model.clone() else {
            return self.toast(Tone::Neutral, "Select a model first", None, cx);
        };
        self.play_batch.cancel();
        if force_rerun {
            self.play_batch.invalidate_results();
        }
        let Some(start_idx) = self.next_pending_batch_index(0, &model_id, self.play_a_e2e()) else {
            return self.toast(Tone::Neutral, "All batch images are already up to date", None, cx);
        };
        self.play_batch.run_gen += 1;
        let run_gen = self.play_batch.run_gen;
        self.play_batch.running = true;
        self.run_play_batch_step(run_gen, start_idx, cx);
        cx.notify();
    }

    fn next_pending_batch_index(&self, from: usize, model_id: &str, e2e: bool) -> Option<usize> {
        (from..self.play_batch.items.len()).find(|&i| self.batch_fresh_result(i, model_id, e2e).is_none())
    }

    fn run_play_batch_step(&mut self, run_gen: u64, idx: usize, cx: &mut Context<Self>) {
        if !self.play_batch.running
            || self.play_batch.run_gen != run_gen
            || idx >= self.play_batch.items.len()
        {
            return;
        }
        let Some(model_id) = self.play_model.clone() else {
            self.play_batch.cancel();
            return;
        };
        let item = &mut self.play_batch.items[idx];
        item.status = BatchItemStatus::Running;
        let (source, name, per_class) =
            (item.source.clone(), item.name.to_string(), self.play_thresholds.per_class.clone());
        let (req_template, floor) = self.build_predict_request(
            model_id.clone(),
            PredictInput::Dataset { dataset_id: String::new(), image_id: String::new() },
            &per_class,
        );
        let (iou_bits, target, local_gen, ticket) = (
            self.play_iou.to_bits(),
            self.play_target,
            crate::local::generation(),
            crate::local::Ticket::take(&self.play_batch.line),
        );
        self.fetch(
            cx,
            move |api| {
                let (input, dims, content_hash) = prepare_batch_input(api, source, name, target.is_some())?;
                let req = PredictRequest { input, ..req_template };
                let mut pred = execute_predict(api, &req, target, local_gen, &ticket)?;
                normalize_box_names(&mut pred);
                let (width, height) = dims.unwrap_or((pred.image.width, pred.image.height));
                Ok(BatchItemResult {
                    pred,
                    width,
                    height,
                    model_id: req.model_id,
                    iou_bits,
                    target,
                    floor,
                    per_class_conf: per_class,
                    content_hash,
                })
            },
            move |this, r, cx| this.play_batch_step_answered(run_gen, idx, &model_id, r, cx),
        );
    }

    pub(crate) fn play_batch_step_answered(
        &mut self,
        run_gen: u64,
        idx: usize,
        model_id: &str,
        r: ApiResult<BatchItemResult>,
        cx: &mut Context<Self>,
    ) {
        if !self.play_batch.running || self.play_batch.run_gen != run_gen {
            return;
        }
        if idx >= self.play_batch.items.len() || self.play_model.as_deref() != Some(model_id) {
            self.play_batch.cancel();
            return;
        }
        match r {
            Ok(res) => {
                let stage_matches = self.play_image.as_ref().is_some_and(|i| {
                    i.batch_ref == Some((self.play_batch.batch_id, idx))
                        && i.content_hash() == res.content_hash
                });
                if idx == self.play_batch.active
                    && stage_matches
                    && self.play_loading.is_none()
                    && !self.play_pred_pending
                {
                    let meta = batch_item_meta(self.play_image_gen, &res);
                    self.apply_pred_a_ready(res.pred.clone(), meta);
                }
                self.play_batch.items[idx].status = BatchItemStatus::Done(res);
                self.reconcile_play_batch_active(cx);
            }
            Err(e) => {
                if e.code == "server_unreachable" {
                    self.store.note_reachability(Some(&e));
                }
                self.play_batch.items[idx].status = BatchItemStatus::Failed(e.message);
            }
        }
        let e2e = self.play_a_e2e();
        if let Some(next_idx) = self.next_pending_batch_index(idx + 1, model_id, e2e) {
            self.run_play_batch_step(run_gen, next_idx, cx);
        } else {
            self.play_batch.running = false;
            let s = self.play_batch.summary(
                Some(model_id),
                self.play_iou,
                self.play_target,
                self.play_conf,
                &self.play_thresholds.per_class,
                self.play_class,
                e2e,
            );
            if s.failed > 0 {
                self.toast(
                    Tone::Warning,
                    "Batch run finished with errors",
                    Some(format!("{} succeeded · {} failed", s.done, s.failed).into()),
                    cx,
                );
            }
        }
    }

    fn export_batch_text(
        &mut self,
        built: Option<anyhow::Result<(String, String, String)>>,
        empty_title: &'static str,
        empty_body: &'static str,
        ok_title: &'static str,
        err_title: &'static str,
        cx: &mut Context<Self>,
    ) {
        match built {
            Some(res) => self.save_text_export(res, ok_title, err_title, cx),
            None => self.toast(Tone::Neutral, empty_title, Some(empty_body.into()), cx),
        }
    }

    pub fn export_play_batch_json(&mut self, cx: &mut Context<Self>) {
        let built = self.build_play_batch_export_json();
        self.export_batch_text(
            built,
            "Nothing to export yet",
            "Run at least one batch image first.",
            "Exported Batch JSON",
            "Batch JSON export failed",
            cx,
        );
    }

    pub fn export_play_batch_csv(&mut self, cx: &mut Context<Self>) {
        let built = self.build_play_batch_export_csv().map(Ok);
        self.export_batch_text(
            built,
            "Nothing to export yet",
            "Run at least one batch image first.",
            "Exported Batch CSV",
            "Batch CSV export failed",
            cx,
        );
    }

    pub fn export_play_batch_summary_csv(&mut self, cx: &mut Context<Self>) {
        let built = self.build_play_batch_summary_csv().map(Ok);
        self.export_batch_text(
            built,
            "Nothing to export",
            "No batch images match the active QA filter.",
            "Exported Batch Summary CSV",
            "Batch Summary CSV export failed",
            cx,
        );
    }
}
