//! Mock inference preset resolution and synthetic latency-budget profiling for the built-in demo.

use crate::api::*;

use super::{MockBackend, err};

const MAX_PROFILE_IMGSZ: u32 = 2048;
const MAX_PROFILE_MAX_DET: u32 = 3_000;
const MAX_PROFILE_WARMUP: u32 = 20;
const MAX_PROFILE_REPEATS: u32 = 100;
const MAX_PROFILE_PIXEL_PASSES: u64 = 640 * 640 * 256;

fn check_profile_request(req: &InferenceProfileRequest) -> ApiResult<()> {
    if let Some(b) = req.budget_ms
        && (!b.is_finite() || b <= 0.0)
    {
        return Err(err("invalid_body", format!("field `budget_ms`: must be finite and > 0, got {b}")));
    }
    if req.override_preset == Some(InferencePreset::Unknown) {
        return Err(err("invalid_body", "field `override_preset`: expected fast, balanced, or accurate"));
    }
    if req.task == Some(InferenceTask::Unknown) {
        return Err(err("invalid_body", "field `task`: expected predict or val"));
    }
    if let Some(s) = req.imgsz
        && (!s.is_multiple_of(32) || !(32..=MAX_PROFILE_IMGSZ).contains(&s))
    {
        return Err(err(
            "invalid_body",
            format!("field `imgsz`: must be a multiple of 32 in 32..={MAX_PROFILE_IMGSZ}, got {s}"),
        ));
    }
    if let Some(c) = req.conf
        && !(0.0..=1.0).contains(&c)
    {
        return Err(err("invalid_body", format!("field `conf`: must be in 0..=1, got {c}")));
    }
    if let Some(m) = req.max_det
        && (m == 0 || m > MAX_PROFILE_MAX_DET)
    {
        return Err(err(
            "invalid_body",
            format!("field `max_det`: must be in 1..={MAX_PROFILE_MAX_DET}, got {m}"),
        ));
    }
    if let Some(w) = req.warmup
        && w > MAX_PROFILE_WARMUP
    {
        return Err(err(
            "invalid_body",
            format!("field `warmup`: must be at most {MAX_PROFILE_WARMUP}, got {w}"),
        ));
    }
    if let Some(r) = req.repeats
        && (r == 0 || r > MAX_PROFILE_REPEATS)
    {
        return Err(err(
            "invalid_body",
            format!("field `repeats`: must be in 1..={MAX_PROFILE_REPEATS}, got {r}"),
        ));
    }
    if let Some(s) = req.imgsz {
        check_profile_workload(s, req)?;
    }
    match (&req.dataset_id, &req.image_id) {
        (None, None) => {}
        (Some(ds), Some(im)) if !ds.trim().is_empty() && !im.trim().is_empty() => {}
        _ => {
            return Err(err(
                "invalid_body",
                "field `dataset_id`: dataset_id and image_id must both be non-empty when profiling on a dataset image",
            ));
        }
    }
    Ok(())
}

fn check_profile_workload(model_imgsz: u32, req: &InferenceProfileRequest) -> ApiResult<()> {
    let imgsz = req.imgsz.unwrap_or(model_imgsz);
    if !imgsz.is_multiple_of(32) || !(32..=MAX_PROFILE_IMGSZ).contains(&imgsz) {
        return Err(err(
            "invalid_body",
            format!(
                "field `imgsz`: effective imgsz must be a multiple of 32 in 32..={MAX_PROFILE_IMGSZ}, got {imgsz}"
            ),
        ));
    }
    let passes = req.warmup.unwrap_or(5) as u64 + req.repeats.unwrap_or(20) as u64;
    let pixel_passes = (imgsz as u64).saturating_mul(imgsz as u64).saturating_mul(passes);
    if pixel_passes > MAX_PROFILE_PIXEL_PASSES {
        return Err(err(
            "invalid_body",
            format!(
                "field `repeats`: combined profiling workload ({imgsz}x{imgsz} x {passes} passes) exceeds the server limit ({MAX_PROFILE_PIXEL_PASSES} pixel-passes)"
            ),
        ));
    }
    Ok(())
}

/// Resolves deterministic mock [`EffectiveInference`] metadata matching `folo-vision::preset`.
#[allow(clippy::too_many_arguments)]
pub(super) fn mock_effective(
    m: &Model,
    arch: &str,
    task: InferenceTask,
    preset: Option<InferencePreset>,
    conf: f32,
    iou: Option<f32>,
    max_det: u32,
    multi_view: Option<&str>,
    imgsz: Option<u32>,
    rect: Option<bool>,
) -> EffectiveInference {
    let raw_legacy = preset.is_none() && iou.is_some();
    let eff_preset = if raw_legacy { None } else { Some(preset.unwrap_or(InferencePreset::Balanced)) };
    let is_o2o = m.head == Head::O2o;
    let is_coco = m.classes.len() == 80
        && m.classes.first().map(String::as_str) == Some("person")
        && m.classes.last().map(String::as_str) == Some("toothbrush")
        && m.source == Some(ModelSource::Published);
    let tier = if is_o2o {
        "o2o"
    } else if arch.starts_with("folo2-") {
        "iou_head"
    } else if is_coco {
        "coco_o2m"
    } else {
        "custom_o2m"
    };
    let default_iou = if matches!(
        (tier, eff_preset),
        ("coco_o2m", Some(InferencePreset::Balanced | InferencePreset::Accurate))
            | ("custom_o2m", Some(InferencePreset::Accurate))
    ) {
        0.78
    } else {
        0.70
    };
    let fusion =
        if raw_legacy || is_o2o || eff_preset == Some(InferencePreset::Fast) { "none" } else { "sebf" };
    let score = if raw_legacy || is_o2o || tier == "iou_head" || eff_preset == Some(InferencePreset::Fast) {
        "none"
    } else if is_coco {
        "dfl-rank"
    } else if eff_preset == Some(InferencePreset::Accurate) {
        "dfl-loop"
    } else {
        "none"
    };
    let mut refine_edges = tier == "coco_o2m" && eff_preset == Some(InferencePreset::Accurate);
    let mut notes = Vec::new();
    if refine_edges && let Some(mv) = multi_view {
        refine_edges = false;
        notes.push(format!("edge refinement skipped for {mv} inference"));
    }
    if !raw_legacy {
        if tier == "iou_head" && eff_preset != Some(InferencePreset::Fast) {
            notes.push("SEBF preserves native iou_head scoring".into());
        } else if tier == "custom_o2m" && eff_preset == Some(InferencePreset::Balanced) {
            notes.push("custom checkpoint uses model-free SEBF without COCO score calibration".into());
        } else if tier == "custom_o2m" && eff_preset == Some(InferencePreset::Accurate) {
            notes.push("custom checkpoint uses analytical DFL-Loop without COCO edge refinement".into());
        } else if is_o2o && eff_preset != Some(InferencePreset::Fast) {
            notes.push("end-to-end o2o head uses NMS-free top-k selection".into());
        }
    }
    let eff_iou = iou.unwrap_or(default_iou);
    let mut overrides = Vec::new();
    if imgsz.is_some() {
        overrides.push("imgsz".into());
    }
    if rect.is_some() {
        overrides.push("rect".into());
    }
    if (conf - if task == InferenceTask::Val { 0.001 } else { 0.25 }).abs() > 1e-6 {
        overrides.push("conf".into());
    }
    if iou.is_some_and(|v| (v - default_iou).abs() > 1e-6) {
        overrides.push("iou".into());
    }
    if max_det != 300 {
        overrides.push("max_det".into());
    }
    EffectiveInference {
        preset: eff_preset,
        task,
        imgsz: imgsz.unwrap_or(m.imgsz),
        rect: rect.unwrap_or(task == InferenceTask::Predict),
        conf,
        iou: eff_iou,
        max_det,
        multi_label: task == InferenceTask::Val,
        head: if is_o2o { "o2o".into() } else { "o2m".into() },
        fusion: fusion.into(),
        fusion_iou: 0.75,
        score: score.into(),
        nms_kind: "standard".into(),
        nms_sigma: None,
        iou_alpha: 0.5,
        refine_edges,
        checkpoint_profile: tier.into(),
        overrides,
        notes,
    }
}

impl MockBackend {
    pub(super) fn profile_model_impl(
        &self,
        id: &str,
        req: &InferenceProfileRequest,
    ) -> ApiResult<InferenceProfileReport> {
        self.check()?;
        check_profile_request(req)?;
        let m = self.model(id)?;
        let arch = self.model_arch(id)?.unwrap_or_else(|| m.arch.as_str().into());
        check_profile_workload(m.imgsz, req)?;
        let busy = self.runs.lock().unwrap().iter().any(|f| {
            !self.fixture_runs.contains(&f.run.id)
                && f.cloud.is_none()
                && Self::snapshot(f).status.is_active()
        });
        if busy {
            return Err(err(
                "run_active",
                "a training run is queued or running; profiling now would measure both slower",
            )
            .with_hint("wait until it finishes (or stop it), then profile again"));
        }
        let task = req.task.unwrap_or(InferenceTask::Predict);
        let imgsz = req.imgsz.unwrap_or(m.imgsz);
        let (width, height, probe_source) = match (&req.dataset_id, &req.image_id) {
            (Some(ds), Some(img)) => {
                let im = self
                    .fixture(ds)?
                    .images
                    .iter()
                    .find(|im| &im.id == img)
                    .ok_or_else(|| err("image_not_found", format!("No image {img}")))?;
                (im.width, im.height, "image")
            }
            _ => (640, 480, "synthetic"),
        };
        let scale = match m.arch.as_str() {
            "folo-n" => 1.0,
            "folo-s" => 1.7,
            "folo-m" => 3.1,
            _ => 5.4,
        } * (imgsz as f64 / 640.0).powi(2);
        let pre = 0.62 * scale.sqrt();
        let inf = 2.9 * scale;
        let presets: Vec<PresetProfileEntry> = InferencePreset::ALL
            .into_iter()
            .map(|preset| {
                let eff = mock_effective(
                    m,
                    &arch,
                    task,
                    Some(preset),
                    req.conf.unwrap_or(if task == InferenceTask::Val { 0.001 } else { 0.25 }),
                    None,
                    req.max_det.unwrap_or(300),
                    None,
                    req.imgsz,
                    req.rect,
                );
                let post = if eff.fusion == "none" {
                    0.16
                } else if eff.refine_edges {
                    0.92
                } else if eff.score == "none" {
                    0.34
                } else {
                    0.46
                };
                let med = pre + inf + post;
                PresetProfileEntry {
                    preset,
                    effective: eff,
                    median_ms: med,
                    p90_ms: med * 1.07,
                    p95_ms: med * 1.10,
                    min_ms: med * 0.95,
                    max_ms: med * 1.14,
                    preprocess_ms: pre,
                    inference_ms: inf,
                    postprocess_ms: post,
                    mean_detections: 4.0,
                    meets_budget: req.budget_ms.map(|b| med <= b),
                }
            })
            .collect();
        let format_budget = |b: f64| {
            if b >= 1.0 {
                format!("{b:.1}")
            } else if b >= 0.05 {
                format!("{b:.2}")
            } else {
                format!("{b}")
            }
        };
        let same_exec = |a: &PresetProfileEntry, b: &PresetProfileEntry| {
            a.effective.fusion == b.effective.fusion
                && a.effective.score == b.effective.score
                && a.effective.refine_edges == b.effective.refine_edges
                && (a.effective.iou - b.effective.iou).abs() < 1e-6
        };
        let distinct: Vec<usize> =
            (0..presets.len()).filter(|&i| !(0..i).any(|p| same_exec(&presets[p], &presets[i]))).collect();
        let bal_distinct = !same_exec(&presets[1], &presets[0]);
        let acc_distinct = !same_exec(&presets[2], &presets[1]);
        let (recommended, meets_budget, mut reason) = match req.budget_ms {
            Some(b) => {
                let b_str = format_budget(b);
                if acc_distinct && presets[2].median_ms <= b {
                    (
                        InferencePreset::Accurate,
                        Some(true),
                        format!(
                            "accurate meets the {b_str} ms budget (median {:.2} ms)",
                            presets[2].median_ms
                        ),
                    )
                } else if bal_distinct && presets[1].median_ms <= b {
                    (
                        InferencePreset::Balanced,
                        Some(true),
                        format!(
                            "balanced meets the {b_str} ms budget (median {:.2} ms)",
                            presets[1].median_ms
                        ),
                    )
                } else if presets[0].median_ms <= b {
                    (
                        InferencePreset::Fast,
                        Some(true),
                        format!("fast meets the {b_str} ms budget (median {:.2} ms)", presets[0].median_ms),
                    )
                } else {
                    let fastest_idx = distinct
                        .iter()
                        .copied()
                        .min_by(|&a, &c| presets[a].median_ms.total_cmp(&presets[c].median_ms))
                        .unwrap_or(0);
                    let fastest = &presets[fastest_idx];
                    (
                        fastest.preset,
                        Some(false),
                        format!(
                            "fastest measured preset ({}, median {:.2} ms) exceeds the {b_str} ms budget",
                            fastest.preset, fastest.median_ms
                        ),
                    )
                }
            }
            None => (
                InferencePreset::Balanced,
                None,
                format!(
                    "balanced is the checkpoint-aware default (fast {:.2} ms, balanced {:.2} ms, accurate {:.2} ms)",
                    presets[0].median_ms, presets[1].median_ms, presets[2].median_ms
                ),
            ),
        };
        let (selected, overridden) = match req.override_preset {
            Some(ov) => {
                reason.push_str(&format!(" (overridden to {ov})"));
                (ov, true)
            }
            None => (recommended, false),
        };
        Ok(InferenceProfileReport {
            model_id: Some(m.id.clone()),
            arch,
            device: "gpu:0".into(),
            precision: "f32".into(),
            task,
            probe_size: ImageSize { width, height },
            probe_source: probe_source.into(),
            warmup: req.warmup.unwrap_or(5),
            repeats: req.repeats.unwrap_or(20),
            budget_ms: req.budget_ms,
            presets,
            recommended,
            selected,
            overridden,
            meets_budget,
            reason,
        })
    }
}
