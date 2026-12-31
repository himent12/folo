//! The tools that use a model: list models, validate, predict (one image or a batch) and export.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use base64::Engine as _;
use folo_api::{
    ExportSpec, InferencePreset, InferenceProfileRequest, MaskFormat, Model, OnnxSwitches, PredictResponse,
    ValRequest,
};
use folo_server::store::{
    DEFAULT_TTA_SCALES, DEFAULT_VAL_DIAG_BG_IOU, DEFAULT_VAL_DIAG_CONF, DEFAULT_VAL_DIAG_TP_IOU,
    DEFAULT_VAL_DIAG_WORST, DynamicAxes, InferenceSpec, MAX_VAL_DIAG_WORST, OutputOptions, PredictInput,
    PredictOptions, PredictSource, ThresholdCalibration, TileConfig, TtaConfig, ValDiagConfig,
    ValDiagnostics, check_export_axes, check_inference_spec, check_per_class_conf, check_predict_model,
    check_predict_options, check_predict_workload, check_profile_request, check_val_diag_config,
    check_val_inference_spec, parse_nms_kind_str,
};
use rmcp::model::{ContentBlock, Resource};
use serde_json::json;

use super::Progress;
use super::arguments::{check_range, check_unit, ensure, ensure_with};
use super::dispatch::run_blocking;
use super::results::{
    MAX_NAME_CHARS, MAX_RESULT_BYTES, Output, json_len, out, page_of_window, page_window, short,
    summary_classes, trim_to_budget,
};
use crate::batch_cache::MAX_BATCH_BYTES;
use crate::errors::{Error, invalid_arguments, path_not_found_shown, payload_too_large};
use crate::paths::{BatchPath, MAX_BATCH, too_many_inputs};
use crate::server::Inner;
use crate::types::*;

fn to_invalid_args(e: Error) -> Error {
    invalid_arguments(e.body.message)
}

fn check_inference_args(conf: Option<f32>, iou: Option<f32>, imgsz: Option<u32>) -> Result<(), Error> {
    if let Some(c) = conf {
        check_unit("conf", c)?;
    }
    if let Some(i) = iou {
        check_unit("iou", i)?;
    }
    if let Some(s) = imgsz {
        ensure_with(s.is_multiple_of(32) && (32..=4096).contains(&s), || {
            format!("imgsz must be a multiple of 32 in 32..=4096, got {s}")
        })?;
    }
    Ok(())
}

macro_rules! build_spec {
    ($a:ident, $max_det:expr, $imgsz:expr) => {{
        check_inference_args($a.conf, $a.iou, $imgsz)?;
        let nms_kind = $a.nms_kind.as_deref().map(|k| parse_nms_kind_str(k).map_err(to_invalid_args)).transpose()?;
        crate::map_fields!($a => InferenceSpec {
            preset, conf, iou, rect, fusion_iou, iou_alpha, refine_edges;
            max_det: $max_det, fusion: $a.fusion.map(Into::into), score: $a.score.map(Into::into), nms_kind,
        })
    }};
}

/// Largest image accepted by `predict` (as for `POST /api/predict`).
const MAX_IMAGE_BYTES: u64 = 64 * 1024 * 1024;
/// Largest calibrated thresholds JSON file accepted by `predict` / `predict_batch`.
const MAX_THRESHOLDS_BYTES: u64 = 4 * 1024 * 1024;
/// At most this many `predict_batch` failures are listed inline.
const MAX_FAILURES: usize = 50;

/// Default `mask_size` of `predict` and `predict_batch`: about the resolution at which a network predicts masks. The
/// server's own default gives results too long for a tool.
const MASK_SIZE: u32 = 160;

/// Everything that `predict` and `predict_batch` send with an image.
#[derive(Clone)]
struct PredictSettings {
    options: PredictOptions,
    spec: InferenceSpec,
    per_class_conf: Option<BTreeMap<u32, f32>>,
    conf_inclusive: bool,
    output: OutputOptions,
}

impl PredictSettings {
    fn input(&self, model_id: String, source: PredictSource, max_det: u32) -> PredictInput {
        PredictInput {
            model_id,
            source,
            conf: self.spec.conf.unwrap_or_else(folo_api::default_conf),
            iou: self.spec.iou.unwrap_or_else(folo_api::default_iou),
            max_det,
            options: self.options.clone(),
            per_class_conf: self.per_class_conf.clone(),
            conf_inclusive: self.conf_inclusive,
            output: self.output.clone(),
        }
    }

    /// Fills in the defaults of these tools for `model`, and checks that the settings apply to it.
    fn fit(&mut self, model: &Model) -> Result<(), Error> {
        if model.task.as_deref() == Some("segment") {
            self.output.mask_format.get_or_insert(MaskFormat::Polygons);
            self.output.mask_size.get_or_insert(MASK_SIZE);
        }
        let any_image = self.input(model.id.clone(), PredictSource::Upload(Vec::new()), 1);
        check_predict_model(model, &any_image, &self.spec).map_err(|e| match e.body.code.as_str() {
            "invalid_body" => e.body.hint.into_iter().fold(invalid_arguments(e.body.message), Error::hint),
            _ => e,
        })
    }
}

macro_rules! prepare_predict_args {
    ($self:expr, $a:ident, $max_det:expr, $max_det_ov:expr) => {{
        let output = crate::map_fields!($a => OutputOptions {
            classes, agnostic_nms, top_k, mask_format, mask_size, mask_threshold,
        });
        output.check().map_err(to_invalid_args)?;
        let spec = build_spec!($a, $max_det_ov, None);
        let options = build_predict_options(
            $a.tile,
            $a.tile_overlap,
            $a.tile_full_image,
            $a.tta,
            $a.tta_scales.as_deref(),
            $a.tta_hflip,
            $max_det,
        )?;
        let (spec, per_class_conf, conf_inclusive) =
            $self.finalize_predict(spec, &options, $a.thresholds_path, $a.per_class_conf).await?;
        PredictSettings { options, spec, per_class_conf, conf_inclusive, output }
    }};
}

/// Shortens the answer to a prediction until it fits a tool result, and returns what to tell about it. Masks go first,
/// those of the lowest-scoring objects before others. Then whole objects or classes go, also from the end.
fn shorten(r: &mut PredictResponse) -> String {
    let mut size = json_len(r);
    let (masks, found) = (r.masks.len(), r.boxes.len().max(r.probs.len()));
    while size > MAX_RESULT_BYTES
        && let Some(mask) = r.masks.pop()
    {
        size -= json_len(&mask);
    }
    let dropped = trim_to_budget(r, MAX_RESULT_BYTES, |r| {
        r.keypoints.pop();
        r.obb.pop();
        r.boxes.pop().is_some() || r.probs.pop().is_some()
    });
    let mut note = String::new();
    if r.masks.len() < masks {
        let left = masks - r.masks.len();
        note = format!(
            "; masks of the {left} lowest-scoring objects left out to stay under 32 KB (lower mask_size)"
        );
    }
    if dropped > 0 {
        let what = if r.task.as_deref() == Some("classify") {
            "least likely classes"
        } else {
            "lowest-scoring boxes"
        };
        note.push_str(&format!("; {dropped} of {found} left out to stay under 32 KB, the {what}"));
    }
    note
}

/// What a model found, in a few words.
fn found(r: &PredictResponse) -> String {
    let n = r.boxes.len();
    match r.task.as_deref() {
        Some("segment") => format!("{n} objects and their masks"),
        Some("pose") => format!("{n} objects and their keypoints"),
        Some("obb") => format!("{n} oriented boxes"),
        Some("classify") => match r.probs.first() {
            Some(top) => format!("{} ({:.1} %)", short(&top.name, MAX_NAME_CHARS), top.score * 100.0),
            None => "no class".into(),
        },
        _ => format!("{n} boxes"),
    }
}

impl Inner {
    pub(crate) async fn list_models(&self, a: PageArgs) -> Result<Output, Error> {
        let (offset, limit) = page_window(a.cursor.as_deref(), a.limit)?;
        let all = self.blocking(|s| s.list_models_with_arch()).await?;
        let items: Vec<ModelSummary> = all
            .into_iter()
            .map(|(m, arch_name): (Model, String)| {
                let (name, num_classes, classes) =
                    (short(&m.name, MAX_NAME_CHARS), m.classes.len(), summary_classes(&m.classes));
                map_fields!(m => ModelSummary {
                    id, arch, imgsz, metrics, head, trained_with, precision, fused, source, about, task, v2;
                    name: name, arch_name: arch_name, num_classes: num_classes, classes: classes,
                })
            })
            .collect();
        let page = page_of_window(items, offset, limit);
        let summary = format!("{} of {} models", page.items.len(), page.total);
        out(&page, summary)
    }

    pub(super) async fn val(&self, a: ValArgs, progress: &mut Progress) -> Result<Output, Error> {
        let spec = build_spec!(a, None, a.imgsz);
        check_val_inference_spec(&spec).map_err(to_invalid_args)?;
        let diag_enabled = a.diagnostics || a.worst.is_some();
        ensure(
            diag_enabled || (a.diag_conf.is_none() && a.diag_tp_iou.is_none() && a.diag_bg_iou.is_none()),
            "diag_conf, diag_tp_iou and diag_bg_iou require `diagnostics: true` or `worst`",
        )?;
        let diag = diag_enabled
            .then(|| {
                let cfg = ValDiagConfig {
                    worst: a.worst.unwrap_or(DEFAULT_VAL_DIAG_WORST),
                    conf: a.diag_conf.unwrap_or(DEFAULT_VAL_DIAG_CONF),
                    tp_iou: a.diag_tp_iou.unwrap_or(DEFAULT_VAL_DIAG_TP_IOU),
                    bg_iou: a.diag_bg_iou.unwrap_or(DEFAULT_VAL_DIAG_BG_IOU),
                };
                check_val_diag_config(&cfg).map_err(|e| {
                    invalid_arguments(e.body.message).hint(format!(
                        "worst must be in 1..={MAX_VAL_DIAG_WORST}, thresholds in 0..=1 with diag_bg_iou \
                         <= diag_tp_iou"
                    ))
                })?;
                Ok::<_, Error>(cfg)
            })
            .transpose()?;
        self.ensure_dataset(&a.dataset_id).await?;
        progress.report(0.0, Some(1.0), false).await;
        let req = ValRequest {
            model_id: a.model_id,
            dataset_id: a.dataset_id,
            split: a.split,
            imgsz: a.imgsz,
            conf: a.conf.unwrap_or_else(folo_api::default_val_conf),
            iou: a.iou.unwrap_or_else(folo_api::default_iou),
        };
        let out_val = self.blocking(move |s| s.val_with_spec(req, diag, spec)).await?;
        let r = out_val.report;
        progress.report(1.0, Some(1.0), true).await;
        // The dataset's name when the server reports it (older servers send only the id).
        let dataset = r
            .dataset_name
            .as_ref()
            .map_or_else(|| r.dataset_id.clone(), |n| format!("{n} ({})", r.dataset_id));
        let at = r.val.best_f1_conf.map_or(String::new(), |c| format!(" at conf {c:.3}"));
        let preset_tag =
            r.effective.as_ref().and_then(|e| e.preset).map_or(String::new(), |p| format!(" [{p}]"));
        let mut summary = format!(
            "{} on {dataset}/{} ({} images{preset_tag}): mAP50 {:.3}, mAP50-95 {:.3}, P {:.3}, R {:.3}{at}",
            r.model_id,
            r.split.as_str(),
            r.images,
            r.val.map50,
            r.val.map50_95,
            r.val.precision,
            r.val.recall
        );
        let mut result = ValToolResult {
            report: r,
            diagnostics: out_val.diagnostics.map(val_diagnostics_out),
            thresholds: out_val.thresholds.map(threshold_calibration_out),
        };
        if fit_val_result(&mut result) {
            summary.push_str(
                "; calibrated thresholds omitted to stay under 32 KB (use `folo val --save-thresholds` to export full per-class thresholds)",
            );
        } else if let Some(t) = &result.thresholds
            && !t.per_class.is_empty()
        {
            summary.push_str(&format!(
                "; macro-F1 {:.3} ({} calibrated classes)",
                t.macro_f1,
                t.per_class.len()
            ));
        }
        if let Some(d) = &result.diagnostics {
            summary.push_str(&format!(
                "; diag: {}/{} failing (TP {}, FP {}, FN {})",
                d.failing_images, d.images_diagnosed, d.summary.tp, d.summary.fp, d.summary.fn_count
            ));
        }
        out(&result, summary)
    }

    async fn resolve_predict_thresholds(
        &self,
        explicit_conf: Option<f32>,
        thresholds_path: Option<String>,
        per_class_conf: Option<BTreeMap<u32, f32>>,
    ) -> Result<(Option<f32>, Option<BTreeMap<u32, f32>>, bool), Error> {
        if explicit_conf.is_some() && thresholds_path.is_some() {
            return Err(invalid_arguments("give either conf or thresholds_path, not both"));
        }
        match (thresholds_path, per_class_conf) {
            (Some(_), Some(_)) => {
                Err(invalid_arguments("give either thresholds_path or per_class_conf, not both"))
            }
            (Some(p), None) => {
                if p.trim().is_empty() {
                    return Err(invalid_arguments("thresholds_path must not be empty"));
                }
                let paths = self.paths.clone();
                let cal = run_blocking(move || match paths.resolve_for_batch(&p)? {
                    BatchPath::Ready(resolved) => read_thresholds(&resolved),
                    BatchPath::Missing(err) => Err(err),
                })
                .await?;
                if cal.is_empty() {
                    Ok((explicit_conf, None, false))
                } else {
                    Ok((Some(cal.global.best_conf), Some(cal.per_class_map()), true))
                }
            }
            (None, Some(map)) => {
                check_per_class_conf(&map, None).map_err(to_invalid_args)?;
                Ok(if map.is_empty() {
                    (explicit_conf, None, false)
                } else {
                    (explicit_conf, Some(map), true)
                })
            }
            (None, None) => Ok((explicit_conf, None, false)),
        }
    }

    async fn finalize_predict(
        &self,
        mut spec: InferenceSpec,
        options: &PredictOptions,
        thresholds_path: Option<String>,
        per_class_conf: Option<BTreeMap<u32, f32>>,
    ) -> Result<(InferenceSpec, Option<BTreeMap<u32, f32>>, bool), Error> {
        let (conf, per_class_conf, conf_inclusive) =
            self.resolve_predict_thresholds(spec.conf, thresholds_path, per_class_conf).await?;
        spec.conf = conf;
        check_inference_spec(&spec, options).map_err(to_invalid_args)?;
        Ok((spec, per_class_conf, conf_inclusive))
    }

    pub(super) async fn predict(&self, a: PredictArgs) -> Result<Output, Error> {
        ensure(!a.model_id.trim().is_empty(), "model_id must not be empty")?;
        let max_det = a.max_det.unwrap_or_else(folo_api::default_max_det);
        check_range("max_det", max_det, 1, 300)?;
        let mut settings = prepare_predict_args!(self, a, max_det as usize, a.max_det);
        // The file an `image_path` names, for a decode error (the server only sees the uploaded bytes).
        let mut file = None;
        let source = match (a.image_path, a.image_base64, a.dataset_id, a.image_id) {
            (Some(p), None, None, None) => {
                file = Some(folo_api::json::path(&p));
                let paths = self.paths.clone();
                PredictSource::Upload(run_blocking(move || read_image(&paths.resolve(&p)?)).await?)
            }
            (None, Some(b64), None, None) => {
                let bytes = run_blocking(move || decode_image_base64(&b64, MAX_IMAGE_BYTES)).await?;
                ensure(!bytes.is_empty(), "image must not be empty")?;
                PredictSource::Upload(bytes)
            }
            (None, None, Some(dataset_id), Some(image_id)) => {
                ensure(
                    !dataset_id.trim().is_empty() && !image_id.trim().is_empty(),
                    "dataset_id and image_id must not be empty",
                )?;
                self.ensure_dataset(&dataset_id).await?;
                PredictSource::Dataset { dataset_id, image_id }
            }
            _ => {
                return Err(invalid_arguments(
                    "give exactly one image source: image_path, image_base64, or dataset_id + image_id",
                ));
            }
        };
        let model_id = a.model_id.clone();
        settings.fit(&self.blocking(move |s| s.get_model(&model_id)).await?)?;
        let (input, spec) = (settings.input(a.model_id, source, max_det), settings.spec);
        let mut r = self.blocking(move |s| s.predict_with_spec(input, spec)).await.map_err(|mut e| {
            if let Some(f) = &file
                && e.body.code == "image_decode_failed"
            {
                e.body.message = format!("{f}: {}", e.body.message);
            }
            e
        })?;
        // A server that ignores `max_det` must not break the pairs of boxes and what belongs to them.
        let most = max_det as usize;
        r.boxes.truncate(most);
        r.masks.truncate(most);
        r.keypoints.truncate(most);
        r.obb.truncate(most);
        let note = shorten(&mut r);
        let preset_tag =
            r.effective.as_ref().and_then(|e| e.preset).map_or(String::new(), |p| format!(", {p}"));
        let summary = format!(
            "{} on a {}x{} image in {:.1} ms ({}{preset_tag}){note}",
            found(&r),
            r.image.width,
            r.image.height,
            r.timing.total_ms,
            r.device
        );
        out(&r, summary)
    }

    pub(super) async fn predict_batch(
        &self,
        a: PredictBatchArgs,
        progress: &mut Progress,
    ) -> Result<Output, Error> {
        let mut settings = prepare_predict_args!(self, a, folo_api::default_max_det() as usize, None);
        // Validate input source shape and bounds before hitting the store or proxy server.
        let batch_input = match (a.paths, a.glob) {
            (Some(paths), None) => {
                if paths.len() > MAX_BATCH {
                    return Err(too_many_inputs(format!("{} paths given, at most {MAX_BATCH}", paths.len())));
                }
                if paths.is_empty() {
                    return Err(invalid_arguments("paths must not be empty"));
                }
                Ok(paths)
            }
            (None, Some(g)) => Err(g),
            _ => return Err(invalid_arguments("give exactly one of paths or glob")),
        };
        let model_id = a.model_id.clone();
        let model = self.blocking(move |s| s.get_model(&model_id)).await?;
        settings.fit(&model)?;
        check_predict_workload(&settings.options, model.imgsz, None)
            .map_err(|e| e.body.hint.into_iter().fold(invalid_arguments(e.body.message), Error::hint))?;
        let paths: Vec<(String, BatchPath)> = match batch_input {
            Ok(paths) => {
                let policy = self.paths.clone();
                run_blocking(move || {
                    paths
                        .into_iter()
                        .map(|p| policy.resolve_for_batch(&p).map(|r| (folo_api::json::path(&p), r)))
                        .collect()
                })
                .await?
            }
            Err(g) => {
                let paths = self.paths.clone();
                let found = run_blocking(move || paths.expand_glob(&g)).await?;
                if found.is_empty() {
                    return Err(invalid_arguments("the glob matches no files"));
                }
                found.into_iter().map(|p| (folo_api::json::path(&p), BatchPath::Ready(p))).collect()
            }
        };
        let started = Instant::now();
        let total = paths.len() as f64;
        progress.report(0.0, Some(total), false).await;
        let mut images = self.batches.lock().unwrap_or_else(|e| e.into_inner()).images();
        let too_large = |image: usize| {
            let less = if model.task.as_deref() == Some("segment") { ", lower `mask_size`" } else { "" };
            payload_too_large(format!(
                "predict_batch result exceeds the {} MiB prediction cache budget at image {image} of {total}",
                MAX_BATCH_BYTES / (1024 * 1024)
            ))
            .hint(format!("split the batch into fewer images{less} or raise `conf` to return fewer boxes"))
        };
        let mut failed = Vec::new();
        let mut per_class: BTreeMap<String, u64> = BTreeMap::new();
        let (mut boxes_total, mut model_ms) = (0u64, 0f64);
        let mut effective = None;
        for (i, (shown, entry)) in paths.into_iter().enumerate() {
            let res = match entry {
                BatchPath::Ready(path) => {
                    let (model_id, settings) = (a.model_id.clone(), settings.clone());
                    self.blocking(move |s| {
                        let source = PredictSource::Upload(read_image(&path)?);
                        let input = settings.input(model_id, source, folo_api::default_max_det());
                        s.predict_with_spec(input, settings.spec)
                    })
                    .await
                }
                BatchPath::Missing(err) => Err(err),
            };
            match res {
                Ok(r) => {
                    if effective.is_none() {
                        effective = r.effective.as_deref().cloned();
                    }
                    boxes_total += r.boxes.len() as u64;
                    model_ms += r.timing.total_ms;
                    for name in r.boxes.iter().map(|b| &b.name).chain(r.probs.first().map(|c| &c.name)) {
                        *per_class.entry(name.clone()).or_default() += 1;
                    }
                    let mut image =
                        json!({ "path": shown, "image": r.image, "boxes": r.boxes, "timing": r.timing });
                    let of_task = [
                        ("masks", json!(r.masks)),
                        ("keypoints", json!(r.keypoints)),
                        ("obb", json!(r.obb)),
                        ("probs", json!(r.probs)),
                    ];
                    for (name, value) in of_task.into_iter().filter(|(_, v)| *v != json!([])) {
                        image[name] = value;
                    }
                    if !images.push(image) {
                        return Err(too_large(i + 1));
                    }
                }
                // `not_implemented` (older server without `predict_options`, `threshold_calibration`, or
                // `inference_presets`) applies to the whole batch; per-image `invalid_config` (e.g. an
                // oversized image exceeding the tile grid budget) is recorded in `failed` so valid images
                // before and after it are preserved.
                Err(e) if e.body.code == "not_implemented" => {
                    return Err(e);
                }
                Err(e) => {
                    if !images.push(json!({ "path": shown, "error": e.body })) {
                        return Err(too_large(i + 1));
                    }
                    failed.push(BatchFailure { path: shown, code: e.body.code, message: e.body.message });
                }
            }
            progress.report((i + 1) as f64, Some(total), i + 1 == total as usize).await;
        }
        let processed = (images.len() - failed.len()) as u64;
        let stored = self.batches.lock().unwrap_or_else(|e| e.into_inner()).try_insert_next(|id| {
            let mut batch = json!({ "batch_id": id, "model_id": model.id });
            // `json!` would copy the images.
            batch["images"] = images.into_json();
            batch
        });
        let Some(batch_id) = stored else { return Err(too_large(total as usize)) };
        let details_uri = format!("folo://predictions/{batch_id}");
        let failed_total = failed.len() as u64;
        failed.truncate(MAX_FAILURES);
        let mut result = PredictBatchResult {
            batch_id: batch_id.clone(),
            processed,
            failed,
            failed_total,
            task: model.task.clone(),
            boxes_total,
            per_class_counts: per_class,
            timing: BatchTiming {
                total_ms: (started.elapsed().as_secs_f64() * 1e5).round() / 100.0,
                mean_ms: if processed > 0 {
                    (model_ms / processed as f64 * 100.0).round() / 100.0
                } else {
                    0.0
                },
            },
            details_uri: details_uri.clone(),
            effective,
        };
        trim_to_budget(&mut result, MAX_RESULT_BYTES, |r| r.failed.pop().is_some());
        let done = match model.task.as_deref() {
            Some("classify") => format!("{processed} images classified"),
            _ => format!("{processed} images, {boxes_total} boxes"),
        };
        let summary = format!("{done}, {failed_total} failed; per-image results at {details_uri}");
        let mut o = out(&result, summary)?;
        o.links.push(ContentBlock::resource_link(
            Resource::new(details_uri, format!("predictions {batch_id}"))
                .with_description(format!("per-image results of predict_batch with {}", model.name))
                .with_mime_type("application/json"),
        ));
        Ok(o)
    }

    pub(super) async fn profile_model(&self, a: ProfileModelArgs) -> Result<Output, Error> {
        ensure(!a.model_id.trim().is_empty(), "model_id must not be empty")?;
        let req = map_fields!(a => InferenceProfileRequest {
            budget_ms, override_preset, task, imgsz, rect, conf, max_det, warmup, repeats, dataset_id, image_id,
        });
        check_profile_request(&req).map_err(to_invalid_args)?;
        if let Some(ds_id) = req.dataset_id.as_deref() {
            self.ensure_dataset(ds_id).await?;
        }
        let model_id = a.model_id;
        let report = self.blocking(move |s| s.profile_model(&model_id, req)).await?;
        let ms = |p: InferencePreset| {
            let v = report.presets.iter().find(|e| e.preset == p).map_or(0.0, |e| e.median_ms);
            if v >= 0.05 { format!("{v:.2}") } else { format!("{v:.4}") }
        };
        let summary = format!(
            "{} on {} ({}): fast {} ms, balanced {} ms, accurate {} ms -> recommended {} (selected {})",
            report.arch,
            report.device,
            report.precision,
            ms(InferencePreset::Fast),
            ms(InferencePreset::Balanced),
            ms(InferencePreset::Accurate),
            report.recommended,
            report.selected,
        );
        out(&report, summary)
    }

    pub(super) async fn export(&self, a: ExportArgs) -> Result<Output, Error> {
        ensure(
            a.format == folo_api::ExportFormat::Onnx || (a.dynamic_batch.is_none() && a.dynamic_hw.is_none()),
            "dynamic_batch and dynamic_hw only apply to format `onnx`",
        )?;
        ensure(
            !a.dynamic || (a.dynamic_batch != Some(false) && a.dynamic_hw != Some(false)),
            "`dynamic: true` cannot be combined with `dynamic_batch: false` or `dynamic_hw: false`",
        )?;
        let axes = DynamicAxes {
            batch: a.dynamic || a.dynamic_batch.unwrap_or(false),
            hw: a.dynamic || a.dynamic_hw.unwrap_or(false),
        };
        let spec = ExportSpec {
            format: a.format,
            onnx: OnnxSwitches { decode: a.decode, dynamic: axes.batch && axes.hw, half: a.half },
        };
        check_export_axes(&spec, axes).map_err(to_invalid_args)?;
        let r = self.blocking(move |s| s.export_model_with_axes(&a.model_id, spec, axes)).await?;
        out(&r, format!("wrote {} ({} bytes)", r.path, r.bytes))
    }
}

fn threshold_calibration_out(c: ThresholdCalibration) -> ThresholdCalibrationOut {
    ThresholdCalibrationOut {
        global: map_fields!(c.global => OperatingPointOut { best_conf, best_f1, precision, recall }),
        per_class: c
            .per_class
            .into_iter()
            .map(|p| map_fields!(p => ClassThresholdOut { class, best_conf, best_f1, precision, recall, truths, preds }))
            .collect(),
        macro_f1: c.macro_f1,
    }
}

/// Fits `result` within [`MAX_RESULT_BYTES`]: first tries trimming `diagnostics.worst_images` while keeping the
/// full `thresholds` calibration; if even without `worst_images` the payload still exceeds the budget, omits
/// `thresholds` whole (never returning a silently truncated partial calibration), restores `worst_images`, and
/// trims only as many `worst_images` as needed for the remaining budget. Returns `true` when `thresholds` was
/// omitted.
fn fit_val_result(result: &mut ValToolResult) -> bool {
    if json_len(result) <= MAX_RESULT_BYTES {
        return false;
    }
    let trim_worst = |r: &mut ValToolResult| {
        trim_to_budget(r, MAX_RESULT_BYTES, |r| {
            r.diagnostics.as_mut().and_then(|d| d.worst_images.pop()).is_some()
        });
    };
    let saved_worst = result.diagnostics.as_ref().map(|d| d.worst_images.clone());
    trim_worst(result);
    if json_len(result) <= MAX_RESULT_BYTES {
        return false;
    }
    let omitted = result.thresholds.take().is_some();
    if omitted && let Some(worst) = saved_worst {
        if let Some(d) = result.diagnostics.as_mut() {
            d.worst_images = worst;
        }
        trim_worst(result);
    }
    omitted
}

/// Reads a regular file up to `max_bytes`, mapping metadata errors via `on_meta_err` and oversize via `on_too_large`.
fn read_bounded_file(
    path: &Path,
    max_bytes: u64,
    on_meta_err: impl FnOnce(&str, std::io::Error) -> Error,
    on_too_large: impl FnOnce(&str, u64) -> Error,
) -> Result<(String, Vec<u8>), Error> {
    let shown = folo_api::json::path(path);
    let meta = std::fs::metadata(path).map_err(|e| on_meta_err(&shown, e))?;
    if !meta.is_file() {
        return Err(invalid_arguments(format!("{shown} is not a file")));
    }
    if meta.len() > max_bytes {
        return Err(on_too_large(&shown, meta.len()));
    }
    let bytes = std::fs::read(path).map_err(|e| Error::internal(format!("reading {shown}: {e}")))?;
    Ok((shown, bytes))
}

/// Reads and validates a `ThresholdCalibration` JSON file saved by `folo val --save-thresholds`.
fn read_thresholds(path: &Path) -> Result<ThresholdCalibration, Error> {
    let (shown, bytes) = read_bounded_file(
        path,
        MAX_THRESHOLDS_BYTES,
        |shown, e| match e.kind() {
            std::io::ErrorKind::NotFound => path_not_found_shown(shown),
            _ => Error::internal(format!("reading {shown}: {e}")),
        },
        |shown, len| {
            invalid_arguments(format!("{shown} is too large ({len} bytes, max {MAX_THRESHOLDS_BYTES})"))
        },
    )?;
    let cal: ThresholdCalibration = serde_json::from_slice(&bytes)
        .map_err(|e| invalid_arguments(format!("{shown} is not valid ThresholdCalibration JSON: {e}")))?;
    cal.validate().map_err(|e| invalid_arguments(format!("{shown}: {e}")))?;
    Ok(cal)
}

fn val_diagnostics_out(d: ValDiagnostics) -> ValDiagnosticsOut {
    let summary = map_fields!(d.summary => ValDiagnosticsSummaryOut {
        num_truths, num_preds, tp, fp, fn_count, localization_errors,
        class_confusions, duplicate_errors, background_fp, mean_f1, mean_tp_iou,
    });
    let worst_images = d
        .worst_images
        .into_iter()
        .map(|w| {
            map_fields!(w => ImageDiagnosticsOut {
                image_index, image_id, num_truths, num_preds, tp, fp, fn_count,
                localization_errors, class_confusions, duplicate_errors, background_fp, f1, mean_tp_iou,
            })
        })
        .collect();
    map_fields!(d => ValDiagnosticsOut { conf, tp_iou, bg_iou, images_diagnosed, failing_images; summary, worst_images })
}

/// Builds and validates optional SAHI tiling or TTA settings upfront before touching the store or proxy.
fn build_predict_options(
    tile: Option<u32>,
    tile_overlap: Option<f32>,
    tile_full_image: Option<bool>,
    tta: bool,
    tta_scales: Option<&[f32]>,
    tta_hflip: Option<bool>,
    max_det: usize,
) -> Result<PredictOptions, Error> {
    ensure(
        tile.is_some() || (tile_overlap.is_none() && tile_full_image.is_none()),
        "tile_overlap and tile_full_image require `tile` to be set",
    )?;
    ensure(
        tta || (tta_scales.is_none() && tta_hflip.is_none()),
        "tta_scales and tta_hflip require `tta: true`",
    )?;
    ensure(!(tile.is_some() && tta), "`tile` and `tta` cannot be combined in the same prediction call")?;
    let tile_cfg = tile
        .map(|size| {
            let overlap = tile_overlap.unwrap_or(0.2);
            let cfg = TileConfig {
                tile_width: size,
                tile_height: size,
                overlap_x: overlap,
                overlap_y: overlap,
                full_image: tile_full_image.unwrap_or(true),
                max_det,
                ..TileConfig::default()
            };
            cfg.validate().map_err(|e| invalid_arguments(e.to_string()))?;
            Ok::<_, Error>(cfg)
        })
        .transpose()?;
    let tta_cfg = tta
        .then(|| {
            let scales = tta_scales.map_or_else(|| DEFAULT_TTA_SCALES.to_vec(), |s| s.to_vec());
            let cfg = TtaConfig { hflip: tta_hflip.unwrap_or(true), scales, ..TtaConfig::default() };
            cfg.validate().map_err(|e| invalid_arguments(e.to_string()))?;
            Ok::<_, Error>(cfg)
        })
        .transpose()?;
    let opts = PredictOptions { tta: tta_cfg, tile: tile_cfg };
    check_predict_options(&opts).map_err(to_invalid_args)?;
    Ok(opts)
}

/// Reads an image file for inference (non-empty, at most 64 MiB).
fn read_image(path: &Path) -> Result<Vec<u8>, Error> {
    let (_, bytes) = read_bounded_file(
        path,
        MAX_IMAGE_BYTES,
        |shown, _| path_not_found_shown(shown),
        |shown, _| payload_too_large(format!("{shown} is larger than 64 MiB")),
    )?;
    if bytes.is_empty() {
        return Err(invalid_arguments("image must not be empty"));
    }
    Ok(bytes)
}

/// Decodes standard base64 with an upfront encoded-length bound and exact decoded-length bound.
pub(super) fn decode_bounded_base64(
    raw: &str,
    max: u64,
    on_too_large: impl Fn() -> Error,
    on_invalid: impl Fn(base64::DecodeError) -> Error,
) -> Result<Vec<u8>, Error> {
    let trimmed = raw.trim();
    if trimmed.len() as u64 > max.div_ceil(3) * 4 {
        return Err(on_too_large());
    }
    let bytes = base64::engine::general_purpose::STANDARD.decode(trimmed).map_err(on_invalid)?;
    if bytes.len() as u64 > max {
        return Err(on_too_large());
    }
    Ok(bytes)
}

/// The bytes of an `image_base64`, refused as too large over `max` of them.
pub(super) fn decode_image_base64(b64: &str, max: u64) -> Result<Vec<u8>, Error> {
    decode_bounded_base64(
        b64,
        max,
        || payload_too_large("image_base64 is larger than 64 MiB"),
        |e| invalid_arguments(format!("image_base64 is not valid base64: {e}")),
    )
}

#[cfg(test)]
#[path = "models_tests.rs"]
mod tests;
