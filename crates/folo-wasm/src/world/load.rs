//! Byte loading for pixel-space and `WorldVae` latent-space models, plus WebGPU vs CPU backend placement.

use folo_world::{
    LatentFlowWorldModel, RolloutEngine, WorldModel, WorldWeightsMeta, load_world_vae_from_bytes,
    load_world_weights_from_bytes,
};

use super::engine::WorldEngine;
use super::{WorldLoadOptions, WorldRuntime};
use crate::detector::err;
use crate::runtime::{
    BuiltEngine, RuntimeMeta, SharedModel, build_runtime_engine, load_gpu_runtime,
    load_owned_bytes_with_fallback, load_with_backend_fallback,
};

impl WorldRuntime {
    /// Parse a pixel-space `.folo` (`TaskKind::World`) file, place [`folo_world::FlowWorldModel`] on WebGPU
    /// or CPU, and construct a ready-to-step [`WorldRuntime`].
    pub async fn load(bytes: Vec<u8>, opts: WorldLoadOptions) -> Result<Self, String> {
        opts.validate()?;
        load_owned_bytes_with_fallback(
            bytes,
            opts.backend,
            |buf| {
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

    fn build_engine<W: WorldModel + 'static>(
        model: W,
        meta: &WorldWeightsMeta,
        opts: &WorldLoadOptions,
    ) -> Result<BuiltEngine<RolloutEngine<SharedModel<W>>>, String> {
        let params = model.num_parameters();
        build_runtime_engine(
            model,
            params,
            (meta.default_solver, meta.default_denoise_steps),
            (opts.solver, opts.denoise_steps, opts.seed),
            meta.action_space.as_ref(),
            &meta.model.action,
            RolloutEngine::new,
        )
    }

    fn build_cpu_model<W: WorldModel + 'static>(
        model: W,
        meta: WorldWeightsMeta,
        opts: &WorldLoadOptions,
        fallback: Option<String>,
        wrap: fn(RolloutEngine<SharedModel<W>>) -> WorldEngine,
    ) -> Result<Self, String> {
        let built = Self::build_engine(model, &meta, opts)?;
        let rm = RuntimeMeta::from_built(None, opts.precision, fallback, meta.action_space.is_some(), &built);
        Ok(Self::from_parts(wrap(built.engine), rm))
    }

    async fn load_gpu_model<W: WorldModel + 'static>(
        model: W,
        meta: WorldWeightsMeta,
        opts: &WorldLoadOptions,
        wrap: fn(RolloutEngine<SharedModel<W>>) -> WorldEngine,
    ) -> Result<Self, String> {
        let (engine, rm) = load_gpu_runtime(
            model,
            opts.precision,
            meta.action_space.is_some(),
            |m| Self::build_engine(m, &meta, opts),
            RolloutEngine::fork_state,
            |e, a, sc| {
                let s = e.step_with_config(a, sc)?;
                Ok((s.frame, s.reward_tensor, s.done_logits))
            },
            RolloutEngine::restore_state,
        )
        .await?;
        Ok(Self::from_parts(wrap(engine), rm))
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
