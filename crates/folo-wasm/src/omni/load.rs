//! Byte loading for pixel-space and `WorldVae` latent-space FOLO-Omni models, plus WebGPU vs CPU
//! backend placement with a 1-step Euler async-readback probe.

use folo_core::DType;
use folo_gpu::GpuContext;
use folo_omni::{LatentOmniModel, OmniModel, OmniWeightsMeta, load_omni_weights_from_bytes};
use folo_world::{OdeSolver, SampleConfig, load_world_vae_from_bytes};

use super::OmniRuntime;
use super::engine::OmniEngine;
use super::options::OmniLoadOptions;
use super::step::probe_rollout_step_gpu;
use crate::detector::{Backend, err};
use crate::runtime::{
    SharedModel, apply_gpu_precision, cpu_precision_fallback, load_with_backend_fallback, neutral_action,
    resolve_action_space, sample_config_from,
};
use crate::world::WorldPrecision;

/// Maximum single-buffer allocation budget (256 MiB) for an omni checkpoint's frame, context, or memory.
const MAX_OMNI_BUFFER_BYTES: usize = 256 * 1024 * 1024;

impl OmniRuntime {
    /// Parse a `.folo` (`folo.task = "omni"`) file from borrowed bytes onto WebGPU or CPU.
    pub async fn load_from_bytes(bytes: &[u8], opts: OmniLoadOptions) -> Result<Self, String> {
        Self::load(bytes.to_vec(), opts).await
    }

    /// Parse a `.folo` (`folo.task = "omni"`) file from owned bytes onto WebGPU or CPU.
    pub async fn load(bytes: Vec<u8>, opts: OmniLoadOptions) -> Result<Self, String> {
        opts.validate()?;
        if let Some(ref vae_bytes) = opts.vae_bytes {
            return load_with_backend_fallback(
                opts.backend,
                |_| {
                    let pair = load_latent_omni_pair(&bytes, vae_bytes)?;
                    validate_model_dimensions(&pair.0)?;
                    Ok(pair)
                },
                |(m, meta)| Self::load_gpu_model(m, meta, &opts, OmniEngine::latent),
                |(m, meta), fb| Self::build_cpu_model(m, meta, &opts, fb, OmniEngine::latent),
            )
            .await;
        }
        let mut raw = Some(bytes);
        load_with_backend_fallback(
            opts.backend,
            |keep_source| {
                let buf = if keep_source {
                    raw.as_ref().expect("bytes available for first load").clone()
                } else {
                    raw.take().expect("bytes available for final load")
                };
                let (model, meta) = load_omni_weights_from_bytes(buf).map_err(err)?;
                if model.config().latent_space {
                    return Err(
                        "this omni model operates in latent space (latent_space=true) and requires paired WorldVae weights via options.vaeBytes"
                            .into(),
                    );
                }
                validate_model_dimensions(&model)?;
                Ok((model, meta))
            },
            |(m, meta)| Self::load_gpu_model(m, meta, &opts, OmniEngine::pixel),
            |(m, meta), fb| Self::build_cpu_model(m, meta, &opts, fb, OmniEngine::pixel),
        )
        .await
    }

    fn build_cpu_model<M: OmniModel + 'static>(
        model: M,
        meta: OmniWeightsMeta,
        opts: &OmniLoadOptions,
        fallback: Option<String>,
        wrap: fn(SharedModel<M>, SampleConfig, u64) -> folo_omni::Result<OmniEngine>,
    ) -> Result<Self, String> {
        model.eval();
        let sample_cfg = sample_config_from(
            meta.default_solver,
            meta.default_denoise_steps,
            opts.solver,
            opts.denoise_steps,
        )?;
        let seed = opts.seed.unwrap_or(0);
        let action_space = resolve_action_space(meta.action_space.as_ref(), &meta.model.action);
        let params = model.num_parameters();
        let engine = wrap(SharedModel::new(model), sample_cfg, seed).map_err(err)?;
        Ok(Self::from_parts(
            engine,
            Backend::Cpu,
            WorldPrecision::F32,
            None,
            fallback,
            cpu_precision_fallback(opts.precision),
            action_space,
            meta.action_space.is_some(),
            params,
            seed,
            opts.resolved_max_snapshots(),
        ))
    }

    async fn load_gpu_model<M: OmniModel + 'static>(
        mut model: M,
        meta: OmniWeightsMeta,
        opts: &OmniLoadOptions,
        wrap: fn(SharedModel<M>, SampleConfig, u64) -> folo_omni::Result<OmniEngine>,
    ) -> Result<Self, String> {
        let device = folo_gpu::init_async().await.map_err(err)?;
        let ctx = GpuContext::shared().map_err(err)?;
        let (precision, precision_fallback) =
            apply_gpu_precision(&ctx, opts.precision, || model.to_dtype(DType::F16).map_err(err))?;
        model.to_device(device).map_err(err)?;
        model.eval();

        let sample_cfg = sample_config_from(
            meta.default_solver,
            meta.default_denoise_steps,
            opts.solver,
            opts.denoise_steps,
        )?;
        let seed = opts.seed.unwrap_or(0);
        let action_space = resolve_action_space(meta.action_space.as_ref(), &meta.model.action);
        let params = model.num_parameters();

        let mut engine = wrap(SharedModel::new(model), sample_cfg, seed).map_err(err)?;
        let saved = engine.fork_rollout_state();
        let probe_action = neutral_action(&engine.world_config().action);
        let probe_step = engine
            .step_rollout_with_config(&probe_action, &SampleConfig::new(OdeSolver::Euler, 1))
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
            meta.action_space.is_some(),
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
    let (w, h) = (width as usize, height as usize);
    if !w.is_multiple_of(ds) || !h.is_multiple_of(ds) {
        return Err(format!(
            "load: omni image_size {width}x{height} is not divisible by spatial_downsample {ds}"
        ));
    }
    let (lw, lh) = (w / ds, h / ds);
    validate_dimensions_budget(
        w,
        h,
        cfg.context_len,
        codec.latent_channels(),
        lw,
        lh,
        model.memory_shape(1, [lh, lw]),
    )
}

fn check_buf_budget(dims: &[usize], limit: usize, label: &str) -> Result<(), String> {
    dims.iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .filter(|&b| b <= limit)
        .map(|_| ())
        .ok_or_else(|| format!("load: omni checkpoint {label} overflows or exceeds {limit} bytes"))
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
    check_buf_budget(&[width, height, 4], limit, &format!("RGBA frame buffer for {width}x{height}"))?;
    check_buf_budget(&[width, height, 3, 4], limit, &format!("RGB f32 frame buffer for {width}x{height}"))?;
    check_buf_budget(
        &[context_len, channels, latent_h, latent_w, 4],
        limit,
        &format!("f32 context buffer ({context_len}x{channels}x{latent_h}x{latent_w})"),
    )?;
    if let Some([b, c, mh, mw]) = memory_shape {
        check_buf_budget(&[b, c, mh, mw, 4], limit, &format!("f32 memory buffer ({b}x{c}x{mh}x{mw})"))?;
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
    let (vae, _) = load_world_vae_from_bytes(vae_bytes.to_vec()).map_err(err)?;
    Ok((LatentOmniModel::new(omni, vae).map_err(err)?, meta))
}

#[cfg(test)]
mod tests {
    use super::validate_dimensions_budget;

    #[test]
    fn dimension_budget_accepts_normal_and_rejects_oversized_or_overflowing_configs() {
        assert!(validate_dimensions_budget(64, 64, 4, 3, 64, 64, Some([1, 16, 4, 4])).is_ok());
        assert!(validate_dimensions_budget(512, 512, 8, 8, 64, 64, Some([1, 32, 8, 8])).is_ok());
        for (args, needle) in [
            ((0, 32, 2, 3, 32, 32, None), "zero"),
            ((32, 32, 0, 3, 32, 32, None), "zero"),
            ((16_384, 16_384, 1, 3, 16_384, 16_384, None), "overflows or exceeds"),
            ((1024, 1024, 32, 3, 1024, 1024, None), "context buffer"),
            ((usize::MAX, 32, 2, 3, 32, 32, None), "u32::MAX"),
            ((32, 32, usize::MAX, 3, 32, 32, None), "context buffer"),
            ((32, 32, 2, 3, 32, 32, Some([1, 1024, 1024, 1024])), "memory buffer"),
        ] {
            let e = validate_dimensions_budget(args.0, args.1, args.2, args.3, args.4, args.5, args.6)
                .unwrap_err();
            assert!(e.contains(needle), "expected `{needle}` in `{e}`");
        }
    }
}
