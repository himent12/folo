//! Byte loading for pixel-space and `WorldVae` latent-space FOLO-Omni models, plus WebGPU vs CPU
//! backend placement with a 1-step Euler async-readback probe.

use folo_core::DType;
use folo_data::world::{Action, ActionSpace};
use folo_gpu::GpuContext;
use folo_omni::{LatentOmniModel, OmniModel, OmniWeightsMeta, load_omni_weights_from_bytes};
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, load_world_vae_from_bytes};

use super::OmniRuntime;
use super::engine::{OmniEngine, SharedOmniModel};
use super::options::OmniLoadOptions;
use super::step::probe_rollout_step_gpu;
use crate::detector::{Backend, BackendChoice, err};
use crate::world::{WorldPrecision, WorldPrecisionChoice};

/// Maximum single-buffer allocation budget (256 MiB) for an omni checkpoint's RGBA output frame,
/// F32 decoded RGB frame, F32 context tensor, or recurrent spatial memory tensor.
///
/// Checked before constructing CPU or WebGPU engines so crafted or oversized checkpoints reject
/// cleanly with `Err(...)` instead of panicking in `Vec` / `wasm32` capacity allocation.
const MAX_OMNI_BUFFER_BYTES: usize = 256 * 1024 * 1024;

impl OmniRuntime {
    /// Parse a `.folo` (`folo.task = "omni"`) file from borrowed bytes, place [`folo_omni::FoloOmniModel`]
    /// (or paired [`LatentOmniModel`] when `opts.vae_bytes` is supplied) on WebGPU or CPU, and construct
    /// a ready-to-use [`OmniRuntime`].
    pub async fn load_from_bytes(bytes: &[u8], opts: OmniLoadOptions) -> Result<Self, String> {
        Self::load(bytes.to_vec(), opts).await
    }

    /// Parse a `.folo` (`folo.task = "omni"`) file from owned bytes onto WebGPU or CPU.
    ///
    /// Rejects latent-space models (`latent_space = true`) without `opts.vae_bytes`, rejects
    /// pixel-space models (`latent_space = false`) when `opts.vae_bytes` is unexpectedly provided,
    /// and rejects checkpoints whose context or frame buffer dimensions exceed the safe allocation
    /// budget before constructing CPU or WebGPU engines.
    pub async fn load(bytes: Vec<u8>, opts: OmniLoadOptions) -> Result<Self, String> {
        opts.validate()?;
        if let Some(ref vae_bytes) = opts.vae_bytes {
            return Self::load_latent(&bytes, vae_bytes, &opts).await;
        }

        let fallback_bytes = (opts.backend == BackendChoice::Auto).then(|| bytes.clone());
        let (model, meta) = load_omni_weights_from_bytes(bytes).map_err(err)?;
        if model.config().latent_space {
            return Err(
                "this omni model operates in latent space (latent_space=true) and requires paired WorldVae weights via options.vaeBytes"
                    .into(),
            );
        }
        validate_model_dimensions(&model)?;

        let mut fallback = None;
        if opts.backend != BackendChoice::Cpu {
            match Self::load_gpu_model(model, meta, &opts, OmniEngine::pixel).await {
                Ok(rt) => return Ok(rt),
                Err(e) if opts.backend == BackendChoice::Auto => fallback = Some(e),
                Err(e) => return Err(format!("WebGPU backend unavailable: {e}")),
            }
            let raw = fallback_bytes.expect("fallback bytes preserved for Auto backend");
            let (cpu_model, cpu_meta) = load_omni_weights_from_bytes(raw).map_err(err)?;
            validate_model_dimensions(&cpu_model)?;
            return Self::build_cpu_model(cpu_model, cpu_meta, &opts, fallback, OmniEngine::pixel);
        }

        Self::build_cpu_model(model, meta, &opts, fallback, OmniEngine::pixel)
    }

    async fn load_latent(
        model_bytes: &[u8],
        vae_bytes: &[u8],
        opts: &OmniLoadOptions,
    ) -> Result<Self, String> {
        let (model, meta) = load_latent_omni_pair(model_bytes, vae_bytes)?;
        validate_model_dimensions(&model)?;

        let mut fallback = None;
        if opts.backend != BackendChoice::Cpu {
            match Self::load_gpu_model(model, meta, opts, OmniEngine::latent).await {
                Ok(rt) => return Ok(rt),
                Err(e) if opts.backend == BackendChoice::Auto => fallback = Some(e),
                Err(e) => return Err(format!("WebGPU backend unavailable: {e}")),
            }
            let (cpu_model, cpu_meta) = load_latent_omni_pair(model_bytes, vae_bytes)?;
            validate_model_dimensions(&cpu_model)?;
            return Self::build_cpu_model(cpu_model, cpu_meta, opts, fallback, OmniEngine::latent);
        }

        Self::build_cpu_model(model, meta, opts, fallback, OmniEngine::latent)
    }

    fn build_cpu_model<M: OmniModel + 'static>(
        model: M,
        meta: OmniWeightsMeta,
        opts: &OmniLoadOptions,
        fallback: Option<String>,
        wrap: fn(SharedOmniModel<M>, SampleConfig, u64) -> folo_omni::Result<OmniEngine>,
    ) -> Result<Self, String> {
        validate_model_dimensions(&model)?;
        model.eval();
        let precision_fallback = (opts.precision == WorldPrecisionChoice::F16)
            .then(|| "f16 inference requires GPU with shader-f16; running in f32".to_string());
        let sample_cfg = sample_config_from(&meta, opts)?;
        let seed = opts.seed.unwrap_or(0);
        let has_named_action_space = meta.action_space.is_some();
        let action_space = resolve_action_space(&meta);
        let params = model.num_parameters();
        let engine = wrap(SharedOmniModel::new(model), sample_cfg, seed).map_err(err)?;
        Ok(Self::from_parts(
            engine,
            Backend::Cpu,
            WorldPrecision::F32,
            None,
            fallback,
            precision_fallback,
            action_space,
            has_named_action_space,
            params,
            seed,
            opts.resolved_max_snapshots(),
        ))
    }

    async fn load_gpu_model<M: OmniModel + 'static>(
        mut model: M,
        meta: OmniWeightsMeta,
        opts: &OmniLoadOptions,
        wrap: fn(SharedOmniModel<M>, SampleConfig, u64) -> folo_omni::Result<OmniEngine>,
    ) -> Result<Self, String> {
        validate_model_dimensions(&model)?;
        let device = folo_gpu::init_async().await.map_err(err)?;
        let ctx = GpuContext::shared().map_err(err)?;
        let (precision, precision_fallback) = match opts.precision {
            WorldPrecisionChoice::F16 if ctx.caps().shader_f16 => {
                model.to_dtype(DType::F16).map_err(err)?;
                (WorldPrecision::F16, None)
            }
            WorldPrecisionChoice::F16 => {
                (WorldPrecision::F32, Some("WebGPU adapter lacks shader-f16; running in f32".to_string()))
            }
            WorldPrecisionChoice::Auto | WorldPrecisionChoice::F32 => (WorldPrecision::F32, None),
        };
        model.to_device(device).map_err(err)?;
        model.eval();

        let sample_cfg = sample_config_from(&meta, opts)?;
        let seed = opts.seed.unwrap_or(0);
        let has_named_action_space = meta.action_space.is_some();
        let action_space = resolve_action_space(&meta);
        let params = model.num_parameters();
        let shared = SharedOmniModel::new(model);

        // Build the live engine first and probe it with a single 1-step Euler rollout + async
        // readback (`fork` -> `step` -> `download_many_async` -> `restore`) so compiled shaders
        // and recorded `ForwardPlans` are preserved on load while `backend: "auto"` can still fall
        // back cleanly to CPU on adapter/driver errors.
        let mut engine = wrap(shared, sample_cfg, seed).map_err(err)?;
        let saved = engine.fork_rollout_state();
        let probe_action = neutral_action(&engine.world_config().action);
        let probe_cfg = SampleConfig::new(OdeSolver::Euler, 1);
        let probe_step = engine
            .step_rollout_with_config(&probe_action, &probe_cfg)
            .map_err(|e| format!("test pass failed: {e}"))?;
        probe_rollout_step_gpu(&ctx, &probe_step).await.map_err(|e| format!("test pass failed: {e}"))?;
        engine.restore_rollout_state(&saved).map_err(err)?;

        Ok(Self::from_parts(
            engine,
            Backend::Webgpu,
            precision,
            Some(ctx),
            None,
            precision_fallback,
            action_space,
            has_named_action_space,
            params,
            seed,
            opts.resolved_max_snapshots(),
        ))
    }
}

fn validate_model_dimensions<M: OmniModel>(model: &M) -> Result<(), String> {
    let cfg = model.config();
    let [width, height] = cfg.image_size;
    let codec = model.codec();
    let ds = codec.spatial_downsample();
    if ds == 0 {
        return Err("load: invalid omni codec spatial_downsample=0".into());
    }
    let width_usize = width as usize;
    let height_usize = height as usize;
    if !width_usize.is_multiple_of(ds) || !height_usize.is_multiple_of(ds) {
        return Err(format!(
            "load: omni image_size {width}x{height} is not divisible by spatial_downsample {ds}"
        ));
    }
    let latent_w = width_usize / ds;
    let latent_h = height_usize / ds;
    let channels = codec.latent_channels();
    let memory_shape = model.memory_shape(1, [latent_h, latent_w]);
    validate_dimensions_budget(
        width_usize,
        height_usize,
        cfg.context_len,
        channels,
        latent_w,
        latent_h,
        memory_shape,
    )
}

fn validate_dimensions_budget(
    width: usize,
    height: usize,
    context_len: usize,
    channels: usize,
    latent_w: usize,
    latent_h: usize,
    memory_shape: Option<[usize; 4]>,
) -> Result<(), String> {
    let limit = MAX_OMNI_BUFFER_BYTES.min(isize::MAX as usize);
    if width == 0 || height == 0 || context_len == 0 || channels == 0 || latent_w == 0 || latent_h == 0 {
        return Err(format!(
            "load: invalid zero omni checkpoint dimension (image={width}x{height}, latent={latent_w}x{latent_h}, channels={channels}, context_len={context_len})"
        ));
    }
    if u32::try_from(width).is_err() || u32::try_from(height).is_err() {
        return Err(format!("load: omni checkpoint image dimensions {width}x{height} exceed u32::MAX"));
    }

    let rgba_bytes = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .filter(|&b| b <= limit)
        .ok_or_else(|| {
            format!(
                "load: omni checkpoint RGBA frame buffer for {width}x{height} overflows or exceeds {limit} bytes"
            )
        })?;
    let _ = rgba_bytes;

    let _rgb_f32_bytes = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .and_then(|n| n.checked_mul(4))
        .filter(|&b| b <= limit)
        .ok_or_else(|| {
            format!(
                "load: omni checkpoint RGB f32 frame buffer for {width}x{height} overflows or exceeds {limit} bytes"
            )
        })?;

    let _context_bytes = context_len
        .checked_mul(channels)
        .and_then(|n| n.checked_mul(latent_h))
        .and_then(|n| n.checked_mul(latent_w))
        .and_then(|n| n.checked_mul(4))
        .filter(|&b| b <= limit)
        .ok_or_else(|| {
            format!(
                "load: omni checkpoint f32 context buffer ({context_len}x{channels}x{latent_h}x{latent_w}) overflows or exceeds {limit} bytes"
            )
        })?;

    if let Some([b, c, mh, mw]) = memory_shape {
        let _mem_bytes = b
            .checked_mul(c)
            .and_then(|n| n.checked_mul(mh))
            .and_then(|n| n.checked_mul(mw))
            .and_then(|n| n.checked_mul(4))
            .filter(|&bytes| bytes <= limit)
            .ok_or_else(|| {
                format!(
                    "load: omni checkpoint f32 memory buffer ({b}x{c}x{mh}x{mw}) overflows or exceeds {limit} bytes"
                )
            })?;
    }
    Ok(())
}

fn load_latent_omni_pair(
    model_bytes: &[u8],
    vae_bytes: &[u8],
) -> Result<(LatentOmniModel, OmniWeightsMeta), String> {
    let (omni, meta) = load_omni_weights_from_bytes(model_bytes.to_vec()).map_err(err)?;
    if !omni.config().latent_space {
        return Err(
            "load: omni model is pixel-space (latent_space=false); omit options.vaeBytes when loading pixel-space models"
                .into(),
        );
    }
    let (vae, _vae_meta) = load_world_vae_from_bytes(vae_bytes.to_vec()).map_err(err)?;
    let latent = LatentOmniModel::new(omni, vae).map_err(err)?;
    Ok((latent, meta))
}

fn sample_config_from(meta: &OmniWeightsMeta, opts: &OmniLoadOptions) -> Result<SampleConfig, String> {
    let solver = opts.solver.unwrap_or(meta.default_solver);
    let steps = opts.denoise_steps.map_or(meta.default_denoise_steps, |s| s as usize);
    let cfg = SampleConfig::new(solver, steps);
    cfg.validate().map_err(err)?;
    Ok(cfg)
}

fn resolve_action_space(meta: &OmniWeightsMeta) -> ActionSpace {
    if let Some(ref space) = meta.action_space {
        return space.clone();
    }
    match meta.model.action {
        WorldActionConfig::Discrete { num_actions } => {
            ActionSpace::Discrete { names: (0..num_actions).map(|i| format!("action_{i}")).collect() }
        }
        WorldActionConfig::Continuous { dim } => ActionSpace::Continuous {
            dim,
            names: (0..dim).map(|i| format!("dim_{i}")).collect(),
            low: vec![-1.0; dim],
            high: vec![1.0; dim],
        },
    }
}

fn neutral_action(cfg: &WorldActionConfig) -> Action {
    match *cfg {
        WorldActionConfig::Discrete { .. } => Action::Discrete(0),
        WorldActionConfig::Continuous { dim } => Action::Continuous(vec![0.0; dim]),
    }
}

#[cfg(test)]
mod tests {
    use super::validate_dimensions_budget;

    #[test]
    fn dimension_budget_accepts_normal_and_rejects_oversized_or_overflowing_configs() {
        // Normal pixel-space and latent-space configs pass.
        assert!(validate_dimensions_budget(64, 64, 4, 3, 64, 64, Some([1, 16, 4, 4])).is_ok());
        assert!(validate_dimensions_budget(512, 512, 8, 8, 64, 64, Some([1, 32, 8, 8])).is_ok());

        // Zero dimensions reject cleanly.
        assert!(validate_dimensions_budget(0, 32, 2, 3, 32, 32, None).is_err());
        assert!(validate_dimensions_budget(32, 32, 0, 3, 32, 32, None).is_err());

        // Oversized RGBA / RGB frame (> 256 MiB) rejects cleanly without panicking.
        let err_rgba = validate_dimensions_budget(16_384, 16_384, 1, 3, 16_384, 16_384, None).unwrap_err();
        assert!(err_rgba.contains("overflows or exceeds"), "{err_rgba}");

        // Oversized F32 context buffer (> 256 MiB) with moderate frame size rejects cleanly.
        let err_ctx = validate_dimensions_budget(1024, 1024, 32, 3, 1024, 1024, None).unwrap_err();
        assert!(err_ctx.contains("context buffer"), "{err_ctx}");

        // Arithmetic overflow on usize::MAX rejects cleanly.
        let err_ovf = validate_dimensions_budget(usize::MAX, 32, 2, 3, 32, 32, None).unwrap_err();
        assert!(err_ovf.contains("u32::MAX") || err_ovf.contains("overflows"), "{err_ovf}");

        // Huge context_len causing checked_mul overflow rejects cleanly.
        let err_ctx_ovf = validate_dimensions_budget(32, 32, usize::MAX, 3, 32, 32, None).unwrap_err();
        assert!(err_ctx_ovf.contains("context buffer"), "{err_ctx_ovf}");

        // Oversized recurrent memory buffer rejects cleanly.
        let err_mem =
            validate_dimensions_budget(32, 32, 2, 3, 32, 32, Some([1, 1024, 1024, 1024])).unwrap_err();
        assert!(err_mem.contains("memory buffer"), "{err_mem}");
    }
}
