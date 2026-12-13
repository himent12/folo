//! Byte loading for pixel-space and `WorldVae` latent-space models, plus WebGPU vs CPU backend placement.

use folo_core::DType;
use folo_gpu::GpuContext;
use folo_world::{
    LatentFlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, WorldModel, WorldWeightsMeta,
    load_world_vae_from_bytes, load_world_weights_from_bytes,
};

use super::engine::WorldEngine;
use super::step::download_rollout_step_gpu;
use super::{WorldLoadOptions, WorldPrecision, WorldRuntime};
use crate::detector::{Backend, err};
use crate::runtime::{
    SharedModel, apply_gpu_precision, cpu_precision_fallback, load_with_backend_fallback, neutral_action,
    resolve_action_space, sample_config_from,
};

impl WorldRuntime {
    /// Parse a pixel-space `.folo` (`TaskKind::World`) file, place [`folo_world::FlowWorldModel`] on WebGPU
    /// or CPU, and construct a ready-to-step [`WorldRuntime`].
    pub async fn load(bytes: Vec<u8>, opts: WorldLoadOptions) -> Result<Self, String> {
        opts.validate()?;
        let mut raw = Some(bytes);
        load_with_backend_fallback(
            opts.backend,
            |keep_source| {
                let buf = if keep_source {
                    raw.as_ref().expect("bytes available for first load").clone()
                } else {
                    raw.take().expect("bytes available for final load")
                };
                let (model, meta) = load_world_weights_from_bytes(buf).map_err(err)?;
                if model.config().latent_space {
                    return Err(
                        "this world model operates in latent space (latent_space=true) and requires paired WorldVae weights; call load_with_vae (JS: FoloWorld.loadWithVae) with both model and VAE .folo bytes"
                            .into(),
                    );
                }
                Ok((model, meta))
            },
            |(m, meta)| Self::load_gpu_model(m, meta, &opts, WorldEngine::pixel),
            |(m, meta), fb| Self::build_cpu_model(m, meta, &opts, fb, WorldEngine::pixel),
        )
        .await
    }

    /// Parse a latent-space `.folo` (`TaskKind::World`) model paired with a `.folo` (`folo.task = "world-vae"`)
    /// [`folo_world::WorldVae`], move both flow backbone and VAE together onto WebGPU or CPU, and construct
    /// a ready-to-step [`WorldRuntime`].
    pub async fn load_with_vae(
        model_bytes: &[u8],
        vae_bytes: &[u8],
        opts: WorldLoadOptions,
    ) -> Result<Self, String> {
        opts.validate()?;
        load_with_backend_fallback(
            opts.backend,
            |_| load_latent_pair(model_bytes, vae_bytes),
            |(m, meta)| Self::load_gpu_model(m, meta, &opts, WorldEngine::latent),
            |(m, meta), fb| Self::build_cpu_model(m, meta, &opts, fb, WorldEngine::latent),
        )
        .await
    }

    fn build_cpu_model<W: WorldModel + 'static>(
        model: W,
        meta: WorldWeightsMeta,
        opts: &WorldLoadOptions,
        fallback: Option<String>,
        wrap: fn(RolloutEngine<SharedModel<W>>) -> WorldEngine,
    ) -> Result<Self, String> {
        let sample_cfg = sample_config_from(
            meta.default_solver,
            meta.default_denoise_steps,
            opts.solver,
            opts.denoise_steps,
        )?;
        let seed = opts.seed.unwrap_or(0);
        let action_space = resolve_action_space(meta.action_space.as_ref(), &meta.model.action);
        let params = model.num_parameters();
        let engine = RolloutEngine::new(SharedModel::new(model), sample_cfg, seed).map_err(err)?;
        Ok(Self::from_parts(
            wrap(engine),
            Backend::Cpu,
            WorldPrecision::F32,
            None,
            fallback,
            cpu_precision_fallback(opts.precision),
            action_space,
            meta.action_space.is_some(),
            params,
            seed,
        ))
    }

    async fn load_gpu_model<W: WorldModel + 'static>(
        mut model: W,
        meta: WorldWeightsMeta,
        opts: &WorldLoadOptions,
        wrap: fn(RolloutEngine<SharedModel<W>>) -> WorldEngine,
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
        let mut engine = RolloutEngine::new(SharedModel::new(model), sample_cfg, seed).map_err(err)?;

        // Probe WebGPU with a single 1-step Euler pass and async readback to compile shaders and catch
        // adapter/driver errors while `backend: "auto"` can still fall back cleanly to the CPU.
        let saved = engine.fork_state();
        let probe_action = neutral_action(&engine.model().config().action);
        let probe_step = engine
            .step_with_config(&probe_action, &SampleConfig::new(OdeSolver::Euler, 1))
            .map_err(|e| format!("test pass failed: {e}"))?;
        download_rollout_step_gpu(&ctx, &probe_step).await.map_err(|e| format!("test pass failed: {e}"))?;
        engine.restore_state(saved).map_err(err)?;

        Ok(Self::from_parts(
            wrap(engine),
            Backend::Webgpu,
            precision,
            Some(ctx),
            None,
            precision_fallback,
            action_space,
            meta.action_space.is_some(),
            params,
            seed,
        ))
    }
}

fn load_latent_pair(
    model_bytes: &[u8],
    vae_bytes: &[u8],
) -> Result<(LatentFlowWorldModel, WorldWeightsMeta), String> {
    let (flow, meta) = load_world_weights_from_bytes(model_bytes.to_vec()).map_err(err)?;
    if !flow.config().latent_space {
        return Err(
            "load_with_vae: world model is pixel-space (latent_space=false); load it with load() instead of load_with_vae()"
                .into(),
        );
    }
    let (vae, _) = load_world_vae_from_bytes(vae_bytes.to_vec()).map_err(err)?;
    Ok((LatentFlowWorldModel::new(flow, vae).map_err(err)?, meta))
}
