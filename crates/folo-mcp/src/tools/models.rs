//! The tools that use a model: list models, validate, predict (one image or a batch) and export.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use base64::Engine as _;
use folo_api::{ExportSpec, InferencePreset, InferenceProfileRequest, Model, OnnxSwitches, ValRequest};
use folo_server::store::{
    DEFAULT_TTA_SCALES, DEFAULT_VAL_DIAG_BG_IOU, DEFAULT_VAL_DIAG_CONF, DEFAULT_VAL_DIAG_TP_IOU,
    DEFAULT_VAL_DIAG_WORST, DynamicAxes, InferenceSpec, MAX_VAL_DIAG_WORST, PredictInput, PredictOptions,
    PredictSource, ThresholdCalibration, TileConfig, TtaConfig, ValDiagConfig, ValDiagnostics,
    check_export_axes, check_inference_spec, check_per_class_conf, check_predict_options,
    check_predict_workload, check_profile_request, check_val_diag_config, check_val_inference_spec,
    parse_nms_kind_str,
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

struct SpecInputs<'a> {
    preset: Option<InferencePreset>,
    conf: Option<f32>,
    iou: Option<f32>,
    max_det: Option<u32>,
    rect: Option<bool>,
    fusion: Option<BoxFusionArg>,
    fusion_iou: Option<f32>,
    score: Option<ScoreRuleArg>,
    nms_kind: Option<&'a str>,
    iou_alpha: Option<f32>,
    refine_edges: Option<bool>,
}

macro_rules! build_spec {
    ($a:expr, $max_det:expr) => {
        build_inference_spec(crate::map_fields!($a => SpecInputs {
            preset, conf, iou, rect, fusion, fusion_iou, score, iou_alpha, refine_edges;
            max_det: $max_det, nms_kind: $a.nms_kind.as_deref(),
        }))
    };
}

fn build_inference_spec(s: SpecInputs<'_>) -> Result<InferenceSpec, Error> {
    if let Some(c) = s.conf {
        check_unit("conf", c)?;
    }
    if let Some(i) = s.iou {
        check_unit("iou", i)?;
    }
    let nms_kind = s.nms_kind.map(|k| parse_nms_kind_str(k).map_err(to_invalid_args)).transpose()?;
    Ok(crate::map_fields!(s => InferenceSpec {
        preset, conf, iou, max_det, rect, fusion_iou, iou_alpha, refine_edges;
        fusion: s.fusion.map(Into::into), score: s.score.map(Into::into), nms_kind,
    }))
}

/// Largest image accepted by `predict` (as for `POST /api/predict`).
const MAX_IMAGE_BYTES: u64 = 64 * 1024 * 1024;
/// Largest calibrated thresholds JSON file accepted by `predict` / `predict_batch`.
const MAX_THRESHOLDS_BYTES: u64 = 4 * 1024 * 1024;
/// At most this many `predict_batch` failures are listed inline.
const MAX_FAILURES: usize = 50;

macro_rules! predict_common {
    ($a:expr, $max_det:expr, $max_det_ov:expr) => {
        crate::map_fields!($a => PredictCommon {
            preset, conf, iou, rect, fusion, fusion_iou, score, nms_kind, iou_alpha, refine_edges,
            tile, tile_overlap, tile_full_image, tta, tta_scales, tta_hflip, thresholds_path, per_class_conf;
            max_det: $max_det, max_det_ov: $max_det_ov
        })
    };
}

fn make_predict_input(
    model_id: String,
    source: PredictSource,
    spec: &InferenceSpec,
    max_det: u32,
    options: PredictOptions,
    per_class_conf: Option<BTreeMap<u32, f32>>,
    conf_inclusive: bool,
) -> PredictInput {
    PredictInput {
        model_id,
        source,
        conf: spec.conf.unwrap_or_else(folo_api::default_conf),
        iou: spec.iou.unwrap_or_else(folo_api::default_iou),
        max_det,
        options,
        per_class_conf,
        conf_inclusive,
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
                    id, arch, imgsz, metrics, head, trained_with, precision, fused, source, about, v2;
                    name: name, arch_name: arch_name, num_classes: num_classes, classes: classes,
                })
            })
            .collect();
        let page = page_of_window(items, offset, limit);
        let summary = format!("{} of {} models", page.items.len(), page.total);
        out(&page, summary)
    }

    pub(super) async fn val(&self, a: ValArgs, progress: &mut Progress) -> Result<Output, Error> {
        if let Some(s) = a.imgsz {
            ensure_with(s.is_multiple_of(32) && (32..=4096).contains(&s), || {
                format!("imgsz must be a multiple of 32 in 32..=4096, got {s}")
            })?;
        }
        let spec = build_spec!(a, None)?;
        check_val_inference_spec(&spec).map_err(to_invalid_args)?;
        let diag_enabled = a.diagnostics || a.worst.is_some();
        ensure(
            diag_enabled || (a.diag_conf.is_none() && a.diag_tp_iou.is_none() && a.diag_bg_iou.is_none()),
            "diag_conf, diag_tp_iou and diag_bg_iou require `diagnostics: true` or `worst`",
        )?;
        let diag = if diag_enabled {
            let cfg = ValDiagConfig {
                worst: a.worst.unwrap_or(DEFAULT_VAL_DIAG_WORST),
                conf: a.diag_conf.unwrap_or(DEFAULT_VAL_DIAG_CONF),
                tp_iou: a.diag_tp_iou.unwrap_or(DEFAULT_VAL_DIAG_TP_IOU),
                bg_iou: a.diag_bg_iou.unwrap_or(DEFAULT_VAL_DIAG_BG_IOU),
            };
            check_val_diag_config(&cfg).map_err(|e| {
                invalid_arguments(e.body.message)
                    .hint(format!("worst must be in 1..={MAX_VAL_DIAG_WORST}, thresholds in 0..=1 with diag_bg_iou <= diag_tp_iou"))
            })?;
            Some(cfg)
        } else {
            None
        };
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
        let diagnostics = out_val.diagnostics;
        let thresholds = out_val.thresholds;
        progress.report(1.0, Some(1.0), true).await;
        // The dataset's name when the server reports it (older servers send only the id).
        let dataset = match &r.dataset_name {
            Some(name) => format!("{name} ({})", r.dataset_id),
            None => r.dataset_id.clone(),
        };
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
            diagnostics: diagnostics.map(val_diagnostics_out),
            thresholds: thresholds.map(threshold_calibration_out),
        };
        let thresholds_omitted = fit_val_result(&mut result);
        if thresholds_omitted {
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

    async fn prepare_predict(
        &self,
        p: PredictCommon,
    ) -> Result<(PredictOptions, InferenceSpec, Option<BTreeMap<u32, f32>>, bool), Error> {
        let mut spec = build_spec!(p, p.max_det_ov)?;
        let options = build_predict_options(&p)?;
        let (eff_conf_ov, per_class_conf, conf_inclusive) =
            self.resolve_predict_thresholds(p.conf, p.thresholds_path, p.per_class_conf).await?;
        spec.conf = eff_conf_ov;
        check_inference_spec(&spec, &options).map_err(to_invalid_args)?;
        Ok((options, spec, per_class_conf, conf_inclusive))
    }

    pub(super) async fn predict(&self, a: PredictArgs) -> Result<Output, Error> {
        ensure(!a.model_id.trim().is_empty(), "model_id must not be empty")?;
        let max_det = a.max_det.unwrap_or_else(folo_api::default_max_det);
        check_range("max_det", max_det, 1, 300)?;
        let (options, spec, per_class_conf, conf_inclusive) =
            self.prepare_predict(predict_common!(a, max_det as usize, a.max_det)).await?;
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
        let input =
            make_predict_input(a.model_id, source, &spec, max_det, options, per_class_conf, conf_inclusive);
        let mut r = self.blocking(move |s| s.predict_with_spec(input, spec)).await.map_err(|mut e| {
            if let Some(f) = &file
                && e.body.code == "image_decode_failed"
            {
                e.body.message = format!("{f}: {}", e.body.message);
            }
            e
        })?;
        r.boxes.truncate(max_det as usize);
        let dropped = trim_to_budget(&mut r, MAX_RESULT_BYTES, |r| r.boxes.pop().is_some());
        let preset_tag =
            r.effective.as_ref().and_then(|e| e.preset).map_or(String::new(), |p| format!(", {p}"));
        let mut summary = format!(
            "{} boxes on a {}x{} image in {:.1} ms ({}{preset_tag})",
            r.boxes.len(),
            r.image.width,
            r.image.height,
            r.timing.total_ms,
            r.device
        );
        if dropped > 0 {
            summary.push_str(&format!("; {dropped} lowest-scoring boxes left out to stay under 32 KB"));
        }
        out(&r, summary)
    }

    pub(super) async fn predict_batch(
        &self,
        a: PredictBatchArgs,
        progress: &mut Progress,
    ) -> Result<Output, Error> {
        let (options, spec, per_class_conf, conf_inclusive) =
            self.prepare_predict(predict_common!(a, folo_api::default_max_det() as usize, None)).await?;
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
        if let Some(map) = &per_class_conf {
            check_per_class_conf(map, Some(model.classes.len()))?;
        }
        check_predict_workload(&options, model.imgsz, None)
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
        let mut images = Vec::with_capacity(paths.len());
        let mut failed = Vec::new();
        let mut per_class: BTreeMap<String, u64> = BTreeMap::new();
        let (mut boxes_total, mut model_ms) = (0u64, 0f64);
        let mut effective = None;
        for (i, (shown, entry)) in paths.into_iter().enumerate() {
            let res = match entry {
                BatchPath::Ready(path) => {
                    let model_id = a.model_id.clone();
                    let options = options.clone();
                    let per_class_conf = per_class_conf.clone();
                    self.blocking(move |s| {
                        let input = make_predict_input(
                            model_id,
                            PredictSource::Upload(read_image(&path)?),
                            &spec,
                            folo_api::default_max_det(),
                            options,
                            per_class_conf,
                            conf_inclusive,
                        );
                        s.predict_with_spec(input, spec)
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
                    for b in &r.boxes {
                        *per_class.entry(b.name.clone()).or_default() += 1;
                    }
                    images.push(
                        json!({ "path": shown, "image": r.image, "boxes": r.boxes, "timing": r.timing }),
                    );
                }
                // `not_implemented` (older server without `predict_options`, `threshold_calibration`, or
                // `inference_presets`) applies to the whole batch; per-image `invalid_config` (e.g. an
                // oversized image exceeding the tile grid budget) is recorded in `failed` so valid images
                // before and after it are preserved.
                Err(e) if e.body.code == "not_implemented" => {
                    return Err(e);
                }
                Err(e) => {
                    images.push(json!({ "path": shown, "error": e.body }));
                    failed.push(BatchFailure { path: shown, code: e.body.code, message: e.body.message });
                }
            }
            progress.report((i + 1) as f64, Some(total), i + 1 == total as usize).await;
        }
        let processed = (images.len() - failed.len()) as u64;
        let model_id = model.id;
        let Some(batch_id) = self
            .batches
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .try_insert_next(|id| json!({ "batch_id": id, "model_id": model_id, "images": images }))
        else {
            return Err(payload_too_large(format!(
                "predict_batch result exceeds the {} MiB prediction cache budget",
                MAX_BATCH_BYTES / (1024 * 1024)
            ))
            .hint("split the batch into fewer images or raise `conf` to return fewer boxes"));
        };
        let details_uri = format!("folo://predictions/{batch_id}");
        let failed_total = failed.len() as u64;
        failed.truncate(MAX_FAILURES);
        let mut result = PredictBatchResult {
            batch_id: batch_id.clone(),
            processed,
            failed,
            failed_total,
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
        let summary = format!(
            "{processed} images, {boxes_total} boxes, {failed_total} failed; per-image boxes at {details_uri}"
        );
        let mut o = out(&result, summary)?;
        o.links.push(ContentBlock::resource_link(
            Resource::new(details_uri, format!("predictions {batch_id}"))
                .with_description(format!("per-image boxes of predict_batch with {}", model.name))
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

struct PredictCommon {
    preset: Option<InferencePreset>,
    conf: Option<f32>,
    iou: Option<f32>,
    rect: Option<bool>,
    fusion: Option<BoxFusionArg>,
    fusion_iou: Option<f32>,
    score: Option<ScoreRuleArg>,
    nms_kind: Option<String>,
    iou_alpha: Option<f32>,
    refine_edges: Option<bool>,
    tile: Option<u32>,
    tile_overlap: Option<f32>,
    tile_full_image: Option<bool>,
    tta: bool,
    tta_scales: Option<Vec<f32>>,
    tta_hflip: Option<bool>,
    max_det: usize,
    max_det_ov: Option<u32>,
    thresholds_path: Option<String>,
    per_class_conf: Option<BTreeMap<u32, f32>>,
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
fn build_predict_options(p: &PredictCommon) -> Result<PredictOptions, Error> {
    ensure(
        p.tile.is_some() || (p.tile_overlap.is_none() && p.tile_full_image.is_none()),
        "tile_overlap and tile_full_image require `tile` to be set",
    )?;
    ensure(
        p.tta || (p.tta_scales.is_none() && p.tta_hflip.is_none()),
        "tta_scales and tta_hflip require `tta: true`",
    )?;
    ensure(!(p.tile.is_some() && p.tta), "`tile` and `tta` cannot be combined in the same prediction call")?;
    let tile_cfg = if let Some(size) = p.tile {
        let overlap = p.tile_overlap.unwrap_or(0.2);
        let cfg = TileConfig {
            tile_width: size,
            tile_height: size,
            overlap_x: overlap,
            overlap_y: overlap,
            full_image: p.tile_full_image.unwrap_or(true),
            max_det: p.max_det,
            ..TileConfig::default()
        };
        cfg.validate().map_err(|e| invalid_arguments(e.to_string()))?;
        Some(cfg)
    } else {
        None
    };
    let tta_cfg = if p.tta {
        let scales = p.tta_scales.clone().unwrap_or_else(|| DEFAULT_TTA_SCALES.to_vec());
        let cfg = TtaConfig { hflip: p.tta_hflip.unwrap_or(true), scales, ..TtaConfig::default() };
        cfg.validate().map_err(|e| invalid_arguments(e.to_string()))?;
        Some(cfg)
    } else {
        None
    };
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
