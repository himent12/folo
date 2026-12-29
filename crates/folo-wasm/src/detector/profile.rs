//! Automatic browser device/model latency-budget profiling ([`super::Detector::profile`]).
//!
//! Runs warmup and interleaved timed rounds over `fast`, `balanced`, and `accurate` presets directly on
//! the loaded WebGPU or WASM CPU backend, delegating percentile summarization, duplicate-tier collapse,
//! and budget recommendation to [`folo_vision::preset::recommend_profile`].

use folo_api::{InferencePreset, InferenceTask};
use folo_vision::preset::{
    DEFAULT_CPU_REPEATS, DEFAULT_CPU_WARMUP, DEFAULT_GPU_REPEATS, DEFAULT_GPU_WARMUP, DEFAULT_PROBE_SIZE,
    MAX_PROFILE_REPEATS, MAX_PROFILE_WARMUP, MultiViewMode, PresetOverrides, PresetTimingSamples,
    ProfileMeta, recommend_profile, resolve_all_presets, synthetic_probe_image,
};

use super::options::{Backend, ProfileOptions, ProfileResult};
use super::{Detector, Instant, err, ms, validate_rgba};
use crate::runtime::rgb_image_to_rgba;

fn synthetic_probe_rgba(width: u32, height: u32) -> (Vec<u8>, u32, u32) {
    let img = synthetic_probe_image(width, height);
    (rgb_image_to_rgba(&img), img.width, img.height)
}

impl Detector {
    /// Profile `fast`, `balanced`, and `accurate` presets on this detector's active WebGPU or CPU backend,
    /// recommending the highest-quality preset that meets `opts.budget_ms` (or `balanced` when omitted).
    ///
    /// When `probe` is `None`, uses [`synthetic_probe_image`] (`640×480` textured high-contrast canvas);
    /// when `Some((rgba, width, height))`, profiles on that exact image.
    pub async fn profile(
        &self,
        probe: Option<(&[u8], u32, u32)>,
        opts: ProfileOptions,
    ) -> Result<ProfileResult, String> {
        if opts.budget_ms.is_some_and(|b| !b.is_finite() || b <= 0.0) {
            return Err(format!("budgetMs must be finite and > 0, got {}", opts.budget_ms.unwrap()));
        }
        if opts.override_preset == Some(InferencePreset::Unknown) {
            return Err("unknown overridePreset (expected fast, balanced, or accurate)".into());
        }
        let task = opts.task.unwrap_or(InferenceTask::Predict);
        if task == InferenceTask::Unknown {
            return Err("unknown task (expected predict or val)".into());
        }
        if opts.warmup.is_some_and(|w| w > MAX_PROFILE_WARMUP) {
            return Err(format!("warmup must be <= {MAX_PROFILE_WARMUP}, got {}", opts.warmup.unwrap()));
        }
        if opts.repeats.is_some_and(|r| r == 0 || r > MAX_PROFILE_REPEATS) {
            return Err(format!(
                "repeats must be in 1..={MAX_PROFILE_REPEATS}, got {}",
                opts.repeats.unwrap()
            ));
        }

        let (synthetic_buf, rgba_w_h_src) = match probe {
            Some((bytes, w, h)) => {
                validate_rgba(bytes, w, h)?;
                (None, Some((bytes, w, h, "image")))
            }
            None => (Some(synthetic_probe_rgba(DEFAULT_PROBE_SIZE[0], DEFAULT_PROBE_SIZE[1])), None),
        };
        let (rgba, width, height, probe_source) = match (&synthetic_buf, rgba_w_h_src) {
            (_, Some(p)) => p,
            (Some((buf, w, h)), None) => (buf.as_slice(), *w, *h, "synthetic"),
            _ => unreachable!(),
        };

        let profile = self.checkpoint_profile();
        let effective_imgsz =
            opts.imgsz.or_else(|| (self.base_cfg.imgsz != profile.imgsz).then_some(self.base_cfg.imgsz));
        let overrides = PresetOverrides {
            imgsz: effective_imgsz,
            rect: opts.rect,
            conf: opts.conf,
            max_det: opts.max_det,
            head: opts.head,
            multi_view: MultiViewMode::SinglePass,
            ..PresetOverrides::default()
        };
        let [fast, balanced, accurate] = resolve_all_presets(&profile, task, &overrides)
            .map_err(err)?
            .map(|r| r.with_model_tables(self.predictor.borrow().detector()).map_err(err));
        let resolved = [fast?, balanced?, accurate?];
        for r in &resolved {
            super::validate_imgsz(r.imgsz)?;
        }

        let is_gpu = self.backend == Backend::Webgpu;
        let warmup = opts.warmup.unwrap_or(if is_gpu { DEFAULT_GPU_WARMUP } else { DEFAULT_CPU_WARMUP });
        let repeats = opts.repeats.unwrap_or(if is_gpu { DEFAULT_GPU_REPEATS } else { DEFAULT_CPU_REPEATS });

        // Collapse presets that resolve to identical execution configs so they share warmup and timing samples.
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
        let nms_configs = [resolved[0].nms_config(), resolved[1].nms_config(), resolved[2].nms_config()];

        for &idx in &distinct {
            for _ in 0..warmup {
                self.detect_single_resolved(
                    rgba,
                    width,
                    height,
                    &resolved[idx],
                    &nms_configs[idx],
                    Instant::now(),
                )
                .await?;
            }
        }

        let mut samples = [InferencePreset::Fast, InferencePreset::Balanced, InferencePreset::Accurate]
            .map(|p| PresetTimingSamples::with_capacity(p, repeats));
        let n_distinct = distinct.len();
        for round in 0..repeats {
            for offset in 0..n_distinct {
                let idx = distinct[(round + offset) % n_distinct];
                let t0 = Instant::now();
                let res = self
                    .detect_single_resolved(rgba, width, height, &resolved[idx], &nms_configs[idx], t0)
                    .await?;
                let tm = &res.response.timing;
                samples[idx].push(
                    ms(t0),
                    tm.preprocess_ms,
                    tm.inference_ms,
                    tm.postprocess_ms,
                    res.response.boxes.len(),
                );
            }
        }
        for idx in 0..3 {
            let src = canonical[idx];
            if src != idx {
                let preset = samples[idx].preset;
                samples[idx] = PresetTimingSamples { preset, ..samples[src].clone() };
            }
        }

        let info = self.info();
        let meta = ProfileMeta {
            model_id: (!self.model_id.is_empty()).then(|| self.model_id.clone()),
            arch: info.arch,
            device: info.device,
            precision: info.precision.as_str().to_string(),
            task,
            probe_size: [width, height],
            probe_source: probe_source.to_string(),
            warmup,
            repeats,
        };
        let report = recommend_profile(meta, &resolved, &samples, opts.budget_ms, opts.override_preset)
            .map_err(err)?;
        Ok(ProfileResult { report, backend: self.backend })
    }
}
