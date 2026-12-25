//! Automatic device and model profiler that measures `fast`, `balanced`, and `accurate` presets
//! on the actual hardware and checkpoint to recommend the best feasible preset for a latency budget.

#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(target_arch = "wasm32")]
use web_time::Instant;

use folo_api::{ImageSize, InferencePreset, InferenceProfileReport, InferenceTask, PresetProfileEntry};
use folo_data::Image;

use crate::error::{Error, Result};
use crate::model::Detector;
use crate::predict::{Precision, Predictor};

use super::resolve::{
    CheckpointProfile, MultiViewMode, PresetOverrides, ResolvedInference, resolve_inference,
};

/// Default warmup passes per distinct preset on CPU.
pub const DEFAULT_CPU_WARMUP: usize = 3;
/// Default warmup passes per distinct preset on GPU (warms shaders and `ForwardPlans`).
pub const DEFAULT_GPU_WARMUP: usize = 5;
/// Default timed repeats per preset on CPU.
pub const DEFAULT_CPU_REPEATS: usize = 10;
/// Default timed repeats per preset on GPU.
pub const DEFAULT_GPU_REPEATS: usize = 20;
/// Maximum allowed warmup passes per preset.
pub const MAX_PROFILE_WARMUP: usize = 100;
/// Maximum allowed timed repeats per preset.
pub const MAX_PROFILE_REPEATS: usize = 500;
/// Default dimensions `[width, height]` of [`synthetic_probe_image`].
pub const DEFAULT_PROBE_SIZE: [u32; 2] = [640, 480];

/// Settings for [`profile_predictor`] and [`profile_detector`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProfileConfig {
    /// Optional per-image latency budget in milliseconds (`None` recommends `balanced` while reporting all timings).
    pub budget_ms: Option<f64>,
    /// Optional explicit preset override (`selected` honors this while `recommended` still reflects the profile).
    pub override_preset: Option<InferencePreset>,
    /// Task defaults to profile (`Predict` by default).
    pub task: InferenceTask,
    /// Optional explicit overrides (e.g. `imgsz`, `rect`, `conf`, `max_det`, `head`) held fixed across all presets.
    pub overrides: PresetOverrides,
    /// Warmup passes per distinct preset (`None` chooses device default: 3 CPU / 5 GPU).
    pub warmup: Option<usize>,
    /// Timed repeats per preset (`None` chooses device default: 10 CPU / 20 GPU).
    pub repeats: Option<usize>,
    /// Optional model id echoed in [`InferenceProfileReport::model_id`].
    pub model_id: Option<String>,
    /// Optional device label override (e.g. `"local:RTX 4080 SUPER"`); `None` uses `predictor.device()`.
    pub device_label: Option<String>,
}

impl ProfileConfig {
    /// Validate profiling parameters before touching hardware.
    pub fn validate(&self) -> Result<()> {
        if let Some(b) = self.budget_ms
            && (!b.is_finite() || b <= 0.0)
        {
            return Err(Error::Config(format!("budget_ms must be finite and > 0, got {b}")));
        }
        if self.override_preset == Some(InferencePreset::Unknown) {
            return Err(Error::Config(
                "unknown override_preset (expected fast, balanced, or accurate)".into(),
            ));
        }
        if self.task == InferenceTask::Unknown {
            return Err(Error::Config("unknown inference task (expected predict or val)".into()));
        }
        if let Some(w) = self.warmup
            && w > MAX_PROFILE_WARMUP
        {
            return Err(Error::Config(format!("warmup must be <= {MAX_PROFILE_WARMUP}, got {w}")));
        }
        if let Some(r) = self.repeats
            && (r == 0 || r > MAX_PROFILE_REPEATS)
        {
            return Err(Error::Config(format!("repeats must be in 1..={MAX_PROFILE_REPEATS}, got {r}")));
        }
        if self.overrides.multi_view != MultiViewMode::SinglePass {
            return Err(Error::Config(format!(
                "preset profiling supports single-pass inference, not {}",
                self.overrides.multi_view.as_str()
            )));
        }
        Ok(())
    }

    /// Resolve warmup and repeat counts for `is_gpu`.
    pub fn counts(&self, is_gpu: bool) -> (usize, usize) {
        let warmup = self.warmup.unwrap_or(if is_gpu { DEFAULT_GPU_WARMUP } else { DEFAULT_CPU_WARMUP });
        let repeats = self.repeats.unwrap_or(if is_gpu { DEFAULT_GPU_REPEATS } else { DEFAULT_CPU_REPEATS });
        (warmup, repeats)
    }
}

/// Metadata identifying the profiled model, runtime, and probe setup (shared with WASM profiling).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProfileMeta {
    /// Optional store model id.
    pub model_id: Option<String>,
    /// Model architecture identifier.
    pub arch: String,
    /// Device label (`gpu:0`, `cpu`, `webgpu`, ...).
    pub device: String,
    /// Numeric precision (`f32`, `f16`, `int8`).
    pub precision: String,
    /// Profiled task (`predict` or `val`).
    pub task: InferenceTask,
    /// Probe image dimensions `[width, height]`.
    pub probe_size: [u32; 2],
    /// Probe source (`"image"` or `"synthetic"`).
    pub probe_source: String,
    /// Warmup passes executed per distinct preset.
    pub warmup: usize,
    /// Timed repeats executed per preset.
    pub repeats: usize,
}

/// Raw per-call timing and detection samples collected for one preset.
#[derive(Clone, Debug, PartialEq)]
pub struct PresetTimingSamples {
    /// The preset these samples belong to.
    pub preset: InferencePreset,
    /// End-to-end wall latency in milliseconds per timed call.
    pub total_ms: Vec<f64>,
    /// Preprocess stage latency in milliseconds per timed call.
    pub preprocess_ms: Vec<f64>,
    /// Inference stage latency in milliseconds per timed call.
    pub inference_ms: Vec<f64>,
    /// Postprocess stage latency in milliseconds per timed call.
    pub postprocess_ms: Vec<f64>,
    /// Number of detections emitted per timed call.
    pub detections: Vec<usize>,
}

impl PresetTimingSamples {
    /// Allocate empty sample buffers for `preset` with capacity `repeats`.
    pub fn with_capacity(preset: InferencePreset, repeats: usize) -> Self {
        Self {
            preset,
            total_ms: Vec::with_capacity(repeats),
            preprocess_ms: Vec::with_capacity(repeats),
            inference_ms: Vec::with_capacity(repeats),
            postprocess_ms: Vec::with_capacity(repeats),
            detections: Vec::with_capacity(repeats),
        }
    }

    /// Append one timed call.
    pub fn push(&mut self, total_ms: f64, pre_ms: f64, inf_ms: f64, post_ms: f64, dets: usize) {
        self.total_ms.push(total_ms);
        self.preprocess_ms.push(pre_ms);
        self.inference_ms.push(inf_ms);
        self.postprocess_ms.push(post_ms);
        self.detections.push(dets);
    }
}

/// Deterministic, high-contrast synthetic RGB probe image used when the caller supplies no probe image.
///
/// Contains textured gradients and crisp contrasting geometric shapes so edge-contrast and candidate
/// paths exercise realistic non-uniform pixel distributions rather than a flat gray canvas.
pub fn synthetic_probe_image(width: u32, height: u32) -> Image {
    let w = width.max(32) as usize;
    let h = height.max(32) as usize;
    let mut data = vec![0u8; w * h * 3];
    for y in 0..h {
        let yf = y as f32 / h as f32;
        for x in 0..w {
            let xf = x as f32 / w as f32;
            let checker = (((x / 32) ^ (y / 32)) & 1) as u8 * 18;
            let mut r = (48.0 + 96.0 * xf + checker as f32) as u8;
            let mut g = (56.0 + 88.0 * yf + checker as f32) as u8;
            let mut b = (72.0 + 72.0 * (1.0 - xf) + checker as f32) as u8;

            // High-contrast foreground rectangles and a circle at varied scales.
            if (w / 10..w * 3 / 10).contains(&x) && (h / 5..h * 3 / 5).contains(&y) {
                (r, g, b) = (224, 68, 52);
            } else if (w * 5 / 10..w * 8 / 10).contains(&x) && (h * 4 / 10..h * 8 / 10).contains(&y) {
                (r, g, b) = (44, 184, 132);
            } else {
                let dx = x as i64 - (w * 3 / 4) as i64;
                let dy = y as i64 - (h / 4) as i64;
                let rad = (w.min(h) / 9).max(6) as i64;
                if dx * dx + dy * dy <= rad * rad {
                    (r, g, b) = (236, 204, 58);
                }
            }
            let off = (y * w + x) * 3;
            data[off] = r;
            data[off + 1] = g;
            data[off + 2] = b;
        }
    }
    Image { width: w as u32, height: h as u32, data }
}

/// Linearly interpolated percentile `p` (`0.0..=1.0`) of a finite sample slice.
pub fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() || !p.is_finite() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(f64::total_cmp);
    let idx = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Summarize one preset's raw samples into a [`PresetProfileEntry`].
pub fn summarize_samples(
    resolved: &ResolvedInference,
    samples: &PresetTimingSamples,
    budget_ms: Option<f64>,
) -> PresetProfileEntry {
    let median_ms = percentile(&samples.total_ms, 0.50);
    let p90_ms = percentile(&samples.total_ms, 0.90);
    let p95_ms = percentile(&samples.total_ms, 0.95);
    let min_ms = percentile(&samples.total_ms, 0.0);
    let max_ms = percentile(&samples.total_ms, 1.0);
    let preprocess_ms = percentile(&samples.preprocess_ms, 0.50);
    let inference_ms = percentile(&samples.inference_ms, 0.50);
    let postprocess_ms = percentile(&samples.postprocess_ms, 0.50);
    let mean_detections = if samples.detections.is_empty() {
        0.0
    } else {
        samples.detections.iter().sum::<usize>() as f64 / samples.detections.len() as f64
    };
    PresetProfileEntry {
        preset: samples.preset,
        effective: resolved.to_api(),
        median_ms,
        p90_ms,
        p95_ms,
        min_ms,
        max_ms,
        preprocess_ms,
        inference_ms,
        postprocess_ms,
        mean_detections,
        meets_budget: budget_ms.map(|b| median_ms <= b),
    }
}

/// Resolve all three canonical presets `[Fast, Balanced, Accurate]` for `profile`, `task`, and `overrides`.
pub fn resolve_all_presets(
    profile: &CheckpointProfile,
    task: InferenceTask,
    overrides: &PresetOverrides,
) -> Result<[ResolvedInference; 3]> {
    Ok([
        resolve_inference(profile, Some(InferencePreset::Fast), task, overrides)?,
        resolve_inference(profile, Some(InferencePreset::Balanced), task, overrides)?,
        resolve_inference(profile, Some(InferencePreset::Accurate), task, overrides)?,
    ])
}

/// Format a positive latency budget in milliseconds without losing exact precision.
fn format_budget_ms(budget: f64) -> String {
    if budget >= 1.0 {
        let s = format!("{budget:.1}");
        if s.parse::<f64>() == Ok(budget) {
            return s;
        }
    } else if budget >= 0.05 {
        let s = format!("{budget:.2}");
        if s.parse::<f64>() == Ok(budget) {
            return s;
        }
    }
    format!("{budget}")
}

/// Format a measured latency in milliseconds while never contradicting `budget` due to 2-decimal rounding.
fn format_latency_ms(ms: f64, budget: Option<f64>) -> String {
    if ms >= 0.05 {
        let s = format!("{ms:.2}");
        let contradicts =
            budget.is_some_and(|b| s.parse::<f64>().is_ok_and(|displayed| (ms <= b) != (displayed <= b)));
        if !contradicts {
            return s;
        }
    }
    format!("{ms}")
}

fn validate_timing_slice(
    preset: InferencePreset,
    field: &str,
    values: &[f64],
    require_non_empty: bool,
) -> Result<()> {
    if require_non_empty && values.is_empty() {
        return Err(Error::Config(format!(
            "recommend_profile: preset `{preset}` has no `{field}` timing samples"
        )));
    }
    for &v in values {
        if !v.is_finite() || v < 0.0 {
            return Err(Error::Config(format!(
                "recommend_profile: preset `{preset}` `{field}` contains invalid timing sample {v} (must be finite and >= 0)"
            )));
        }
    }
    Ok(())
}

/// Build an [`InferenceProfileReport`] and choose the recommended preset from measured samples.
///
/// Pure function shared by native (`profile_predictor`) and browser WASM (`folo-wasm`) profilers so
/// percentile calculation, deduplication of identical tiers, budget feasibility, and recommendation
/// rationale match across every surface.
pub fn recommend_profile(
    meta: ProfileMeta,
    resolved: &[ResolvedInference; 3],
    samples: &[PresetTimingSamples; 3],
    budget_ms: Option<f64>,
    override_preset: Option<InferencePreset>,
) -> Result<InferenceProfileReport> {
    if let Some(b) = budget_ms
        && (!b.is_finite() || b <= 0.0)
    {
        return Err(Error::Config(format!("budget_ms must be finite and > 0, got {b}")));
    }
    if override_preset == Some(InferencePreset::Unknown) {
        return Err(Error::Config("unknown override_preset (expected fast, balanced, or accurate)".into()));
    }
    if meta.task == InferenceTask::Unknown {
        return Err(Error::Config("unknown inference task (expected predict or val)".into()));
    }
    for (idx, &want) in InferencePreset::ALL.iter().enumerate() {
        if samples[idx].preset != want {
            return Err(Error::Config(format!(
                "recommend_profile: samples[{idx}] preset must be `{want}`, got `{}`",
                samples[idx].preset
            )));
        }
        if resolved[idx].preset != Some(want) {
            return Err(Error::Config(format!(
                "recommend_profile: resolved[{idx}] preset must be `{want}`, got {:?}",
                resolved[idx].preset
            )));
        }
        if resolved[idx].task != meta.task {
            return Err(Error::Config(format!(
                "recommend_profile: resolved[{idx}] task `{}` does not match report task `{}`",
                resolved[idx].task, meta.task
            )));
        }
        validate_timing_slice(want, "total_ms", &samples[idx].total_ms, true)?;
        validate_timing_slice(want, "preprocess_ms", &samples[idx].preprocess_ms, false)?;
        validate_timing_slice(want, "inference_ms", &samples[idx].inference_ms, false)?;
        validate_timing_slice(want, "postprocess_ms", &samples[idx].postprocess_ms, false)?;
    }

    let entries = [
        summarize_samples(&resolved[0], &samples[0], budget_ms),
        summarize_samples(&resolved[1], &samples[1], budget_ms),
        summarize_samples(&resolved[2], &samples[2], budget_ms),
    ];

    let mut distinct = Vec::with_capacity(3);
    for idx in 0..3 {
        if !(0..idx).any(|p| resolved[idx].same_execution_as(&resolved[p])) {
            distinct.push(idx);
        }
    }
    let accurate_distinct = distinct.contains(&2);
    let balanced_distinct = distinct.contains(&1);

    let (recommended, meets_budget, mut reason) = match budget_ms {
        Some(budget) => {
            let budget_str = format_budget_ms(budget);
            let fmt_ms = |v: f64| format_latency_ms(v, Some(budget));
            if accurate_distinct && entries[2].median_ms <= budget {
                let mut msg = format!(
                    "accurate meets the {budget_str} ms budget (median {} ms, p90 {} ms)",
                    fmt_ms(entries[2].median_ms),
                    fmt_ms(entries[2].p90_ms)
                );
                if entries[2].p90_ms > budget {
                    msg.push_str("; p90 exceeds budget");
                }
                (InferencePreset::Accurate, Some(true), msg)
            } else if balanced_distinct && entries[1].median_ms <= budget {
                let mut msg = format!(
                    "balanced meets the {budget_str} ms budget (median {} ms, p90 {} ms)",
                    fmt_ms(entries[1].median_ms),
                    fmt_ms(entries[1].p90_ms)
                );
                if accurate_distinct {
                    msg.push_str(&format!(
                        "; accurate median {} ms exceeds budget",
                        fmt_ms(entries[2].median_ms)
                    ));
                } else {
                    msg.push_str("; accurate uses identical settings on this checkpoint");
                }
                if entries[1].p90_ms > budget {
                    msg.push_str("; p90 exceeds budget");
                }
                (InferencePreset::Balanced, Some(true), msg)
            } else if entries[0].median_ms <= budget {
                let mut msg = if !balanced_distinct && !accurate_distinct {
                    format!(
                        "fast meets the {budget_str} ms budget (median {} ms, p90 {} ms; all presets resolve identically on this checkpoint)",
                        fmt_ms(entries[0].median_ms),
                        fmt_ms(entries[0].p90_ms)
                    )
                } else if !balanced_distinct {
                    format!(
                        "fast meets the {budget_str} ms budget (median {} ms, p90 {} ms; balanced uses identical settings and accurate median {} ms exceeds budget)",
                        fmt_ms(entries[0].median_ms),
                        fmt_ms(entries[0].p90_ms),
                        fmt_ms(entries[2].median_ms)
                    )
                } else {
                    format!(
                        "fast meets the {budget_str} ms budget (median {} ms, p90 {} ms; balanced median {} ms exceeds budget)",
                        fmt_ms(entries[0].median_ms),
                        fmt_ms(entries[0].p90_ms),
                        fmt_ms(entries[1].median_ms)
                    )
                };
                if entries[0].p90_ms > budget {
                    msg.push_str("; p90 exceeds budget");
                }
                (InferencePreset::Fast, Some(true), msg)
            } else {
                // Pick the lowest measured median among distinct execution tiers, with a stable
                // canonical tie-break (`Fast < Balanced < Accurate` via `Iterator::min_by`).
                let fastest_idx = distinct
                    .iter()
                    .copied()
                    .min_by(|&a, &b| entries[a].median_ms.total_cmp(&entries[b].median_ms))
                    .unwrap_or(0);
                let fastest = &entries[fastest_idx];
                let msg = format!(
                    "fastest measured preset ({}, median {} ms, p90 {} ms) exceeds the {budget_str} ms budget; consider a smaller imgsz, GPU, or lower precision",
                    fastest.preset,
                    fmt_ms(fastest.median_ms),
                    fmt_ms(fastest.p90_ms)
                );
                (fastest.preset, Some(false), msg)
            }
        }
        None => {
            let fmt_ms = |v: f64| format_latency_ms(v, None);
            let msg = if !balanced_distinct && !accurate_distinct {
                format!(
                    "balanced is the default preset (median {} ms); all presets resolve identically on this {} checkpoint",
                    fmt_ms(entries[1].median_ms),
                    resolved[1].tier.as_str()
                )
            } else if !accurate_distinct {
                format!(
                    "balanced is recommended for this {} checkpoint (fast {} ms, balanced {} ms; accurate uses identical settings)",
                    resolved[1].tier.as_str(),
                    fmt_ms(entries[0].median_ms),
                    fmt_ms(entries[1].median_ms)
                )
            } else {
                format!(
                    "balanced is the checkpoint-aware default (fast {} ms, balanced {} ms, accurate {} ms); pass budget_ms to auto-select for a latency target",
                    fmt_ms(entries[0].median_ms),
                    fmt_ms(entries[1].median_ms),
                    fmt_ms(entries[2].median_ms)
                )
            };
            (InferencePreset::Balanced, None, msg)
        }
    };

    let (selected, overridden) = match override_preset {
        Some(ov_preset) => {
            if ov_preset == recommended {
                reason.push_str(&format!(" (explicit override matches recommendation: {ov_preset})"));
            } else {
                reason.push_str(&format!(" (overridden to {ov_preset} by explicit selection)"));
            }
            (ov_preset, true)
        }
        None => (recommended, false),
    };

    Ok(InferenceProfileReport {
        model_id: meta.model_id,
        arch: meta.arch,
        device: meta.device,
        precision: meta.precision,
        task: meta.task,
        probe_size: ImageSize { width: meta.probe_size[0], height: meta.probe_size[1] },
        probe_source: meta.probe_source,
        warmup: meta.warmup as u32,
        repeats: meta.repeats as u32,
        budget_ms,
        presets: entries.to_vec(),
        recommended,
        selected,
        overridden,
        meets_budget,
        reason,
    })
}

/// Precision name matching `folo-cli` and `folo-api` (`"int8"`, `"f16"`, or `"f32"`).
pub(crate) fn predictor_precision_name(predictor: &Predictor) -> &'static str {
    if predictor.detector().int8().is_some() { "int8" } else { predictor.precision().as_str() }
}

/// RAII guard restoring every mutable [`Predictor`] setting on normal return, error, or panic.
struct PredictorStateGuard<'a> {
    predictor: &'a mut Predictor,
    saved_cfg: crate::predict::PredictConfig,
    saved_pcc: Option<std::collections::BTreeMap<u32, f32>>,
    saved_inc: bool,
    saved_multi_label: bool,
    saved_refine_edges: bool,
    saved_max_nms: Option<usize>,
    saved_detailed_timing: bool,
    saved_head: crate::model::HeadMode,
}

impl<'a> PredictorStateGuard<'a> {
    fn new(predictor: &'a mut Predictor) -> Self {
        let saved_cfg = predictor.config().clone();
        let saved_pcc = predictor.per_class_conf().cloned();
        let saved_inc = predictor.conf_inclusive();
        let saved_multi_label = predictor.multi_label();
        let saved_refine_edges = predictor.refine_edges();
        let saved_max_nms = predictor.max_nms();
        let saved_detailed_timing = predictor.detailed_timing();
        let saved_head = predictor.detector().head_mode();
        Self {
            predictor,
            saved_cfg,
            saved_pcc,
            saved_inc,
            saved_multi_label,
            saved_refine_edges,
            saved_max_nms,
            saved_detailed_timing,
            saved_head,
        }
    }
}

impl Drop for PredictorStateGuard<'_> {
    fn drop(&mut self) {
        let mut head_restore = self.saved_cfg.clone();
        head_restore.head = Some(self.saved_head);
        let _ = self.predictor.set_config(head_restore);
        let _ = self.predictor.set_config(self.saved_cfg.clone());
        let _ = self.predictor.set_per_class_conf(self.saved_pcc.clone());
        self.predictor.set_conf_inclusive(self.saved_inc);
        self.predictor.set_multi_label(self.saved_multi_label);
        let _ = self.predictor.set_refine_edges(self.saved_refine_edges);
        self.predictor.set_max_nms(self.saved_max_nms);
        self.predictor.set_detailed_timing(self.saved_detailed_timing);
    }
}

/// Profile `fast`, `balanced`, and `accurate` presets directly on `predictor`'s live device and weights.
///
/// Restores `predictor`'s original configuration on every exit path (including errors and panics).
/// Standardizes `detailed_timing = false` during profiling so wall-time budget measurements are
/// unaffected by artificial mid-pass GPU sync barriers (on unsynchronized GPU paths, queued forward
/// work may therefore surface in `postprocess_ms` readback). Runs warmup passes for each distinct
/// preset config so GPU shaders and `ForwardPlans` are warm, then executes `repeats` interleaved
/// rounds (rotating preset order per round) to reduce drift and shared-machine bias.
pub fn profile_predictor(
    predictor: &mut Predictor,
    probe_images: Option<&[Image]>,
    cfg: &ProfileConfig,
) -> Result<InferenceProfileReport> {
    Ok(profile_predictor_while(predictor, probe_images, cfg, || true)?
        .expect("an unconditional profile always runs to completion"))
}

/// Like [`profile_predictor`], checking `keep_running` before each warmup and timed pass.
/// Cancellation returns `Ok(None)` after restoring the predictor, discarding partial measurements.
pub fn profile_predictor_while(
    predictor: &mut Predictor,
    probe_images: Option<&[Image]>,
    cfg: &ProfileConfig,
    mut keep_running: impl FnMut() -> bool,
) -> Result<Option<InferenceProfileReport>> {
    cfg.validate()?;
    if let Some(imgs) = probe_images {
        if imgs.is_empty() {
            return Err(Error::Config("profile_predictor: probe_images must not be empty".into()));
        }
        for img in imgs {
            if img.width == 0 || img.height == 0 {
                return Err(Error::Config(
                    "profile_predictor: probe image must have positive dimensions".into(),
                ));
            }
            let expected =
                (img.width as usize).checked_mul(img.height as usize).and_then(|n| n.checked_mul(3));
            if expected != Some(img.data.len()) {
                return Err(Error::Config(format!(
                    "profile_predictor: probe image {}x{} expects {:?} RGB bytes, got {}",
                    img.width,
                    img.height,
                    expected,
                    img.data.len()
                )));
            }
        }
    }

    let profile = CheckpointProfile::from_detector(predictor.detector());
    let resolved = resolve_all_presets(&profile, cfg.task, &cfg.overrides)?;
    for r in &resolved {
        r.predict_config().validate()?;
    }
    let (warmup, repeats) = cfg.counts(!predictor.device().is_cpu());

    let synthetic;
    let (images, probe_source): (&[Image], &'static str) = match probe_images {
        Some(imgs) => (imgs, "image"),
        None => {
            synthetic = [synthetic_probe_image(DEFAULT_PROBE_SIZE[0], DEFAULT_PROBE_SIZE[1])];
            (&synthetic[..], "synthetic")
        }
    };
    let probe_size = [images[0].width, images[0].height];

    let samples = {
        let guard = PredictorStateGuard::new(predictor);
        let predictor = &mut *guard.predictor;
        predictor.set_per_class_conf(None)?;
        predictor.set_conf_inclusive(false);
        predictor.set_max_nms(None);
        predictor.set_detailed_timing(false);

        // Map each preset slot to its canonical execution slot so presets resolving to identical
        // runtime configs share warmup and measurements without noisy discrepancies or redundant work.
        let mut canonical = [0usize; 3];
        let mut distinct = Vec::with_capacity(3);
        for idx in 0..3 {
            if let Some(prev) = (0..idx).find(|&p| resolved[idx].same_execution_as(&resolved[p])) {
                canonical[idx] = prev;
            } else {
                canonical[idx] = idx;
                distinct.push(idx);
            }
        }

        // Warmup each distinct preset configuration (compiling GPU shaders & recording ForwardPlans).
        for &idx in &distinct {
            predictor.apply_resolved(&resolved[idx])?;
            for w in 0..warmup {
                if !keep_running() {
                    return Ok(None);
                }
                let img = &images[w % images.len()];
                let _ = predictor.predict(img)?;
            }
        }

        // Interleaved timed rounds with rotating order across distinct presets to cancel drift / contention bias.
        let mut samples = [
            PresetTimingSamples::with_capacity(InferencePreset::Fast, repeats),
            PresetTimingSamples::with_capacity(InferencePreset::Balanced, repeats),
            PresetTimingSamples::with_capacity(InferencePreset::Accurate, repeats),
        ];
        let n_distinct = distinct.len();
        for round in 0..repeats {
            let img = &images[round % images.len()];
            for offset in 0..n_distinct {
                if !keep_running() {
                    return Ok(None);
                }
                let idx = distinct[(round + offset) % n_distinct];
                predictor.apply_resolved(&resolved[idx])?;
                let t0 = Instant::now();
                let pred = predictor.predict(img)?;
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                samples[idx].push(
                    wall_ms,
                    pred.timing.preprocess_ms,
                    pred.timing.inference_ms,
                    pred.timing.postprocess_ms,
                    pred.detections.len(),
                );
            }
        }
        for idx in 0..3 {
            let src = canonical[idx];
            if src != idx {
                samples[idx] = PresetTimingSamples {
                    preset: samples[idx].preset,
                    total_ms: samples[src].total_ms.clone(),
                    preprocess_ms: samples[src].preprocess_ms.clone(),
                    inference_ms: samples[src].inference_ms.clone(),
                    postprocess_ms: samples[src].postprocess_ms.clone(),
                    detections: samples[src].detections.clone(),
                };
            }
        }
        samples
    };

    let meta = ProfileMeta {
        model_id: cfg.model_id.clone(),
        arch: predictor.arch(),
        device: cfg.device_label.clone().unwrap_or_else(|| predictor.device().to_string()),
        precision: predictor_precision_name(predictor).to_string(),
        task: cfg.task,
        probe_size,
        probe_source: probe_source.to_string(),
        warmup,
        repeats,
    };
    recommend_profile(meta, &resolved, &samples, cfg.budget_ms, cfg.override_preset).map(Some)
}

/// Convenience wrapper that builds a [`Predictor`] from `detector` at `precision` and runs [`profile_predictor`].
pub fn profile_detector(
    detector: Detector,
    precision: Precision,
    probe_images: Option<&[Image]>,
    cfg: &ProfileConfig,
) -> Result<InferenceProfileReport> {
    cfg.validate()?;
    let base = crate::predict::PredictConfig {
        imgsz: cfg.overrides.imgsz.unwrap_or_else(|| detector.imgsz()),
        ..Default::default()
    };
    let mut predictor = if detector.int8().is_some() {
        Predictor::from_detector(detector, base)?
    } else {
        Predictor::from_detector_with_precision(detector, base, precision)?
    };
    profile_predictor(&mut predictor, probe_images, cfg)
}
