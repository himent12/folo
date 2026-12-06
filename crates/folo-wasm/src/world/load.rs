//! Byte loading for pixel-space and `WorldVae` latent-space models, plus WebGPU vs CPU backend placement.

use folo_core::DType;
use folo_data::world::{Action, ActionSpace};
use folo_gpu::GpuContext;
use folo_world::{
    LatentFlowWorldModel, OdeSolver, RolloutEngine, SampleConfig, WorldActionConfig, WorldModel,
    WorldWeightsMeta, load_world_vae_from_bytes, load_world_weights_from_bytes,
};

use super::engine::{SharedWorldModel, WorldEngine};
use super::step::{download_tensors_gpu, prepare_download_tensors};
use super::{WorldLoadOptions, WorldPrecision, WorldPrecisionChoice, WorldRuntime};
use crate::detector::{Backend, BackendChoice, err};

impl WorldRuntime {
    /// Parse a pixel-space `.folo` (`TaskKind::World`) file, place [`folo_world::FlowWorldModel`] on WebGPU
    /// or CPU, and construct a ready-to-step [`WorldRuntime`].
    ///
    /// Rejects latent-space world models (`latent_space = true`) with a clear error instructing the caller
    /// to supply paired [`folo_world::WorldVae`] weights via [`Self::load_with_vae`].
    pub async fn load(bytes: Vec<u8>, opts: WorldLoadOptions) -> Result<Self, String> {
        opts.validate()?;
        let fallback_bytes = (opts.backend == BackendChoice::Auto).then(|| bytes.clone());
        let (model, meta) = load_world_weights_from_bytes(bytes).map_err(err)?;
        if model.config().latent_space {
            return Err(
                "this world model operates in latent space (latent_space=true) and requires paired WorldVae weights; call load_with_vae (JS: FoloWorld.loadWithVae) with both model and VAE .folo bytes"
                    .into(),
            );
        }

        let mut fallback = None;
        if opts.backend != BackendChoice::Cpu {
            match Self::load_gpu_model(model, meta, &opts, WorldEngine::pixel).await {
                Ok(rt) => return Ok(rt),
                Err(e) if opts.backend == BackendChoice::Auto => fallback = Some(e),
                Err(e) => return Err(format!("WebGPU backend unavailable: {e}")),
            }
            let raw = fallback_bytes.expect("fallback bytes preserved for Auto backend");
            let (cpu_model, cpu_meta) = load_world_weights_from_bytes(raw).map_err(err)?;
            return Self::build_cpu_model(cpu_model, cpu_meta, &opts, fallback, WorldEngine::pixel);
        }

        Self::build_cpu_model(model, meta, &opts, fallback, WorldEngine::pixel)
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
        let (model, meta) = load_latent_pair(model_bytes, vae_bytes)?;

        let mut fallback = None;
        if opts.backend != BackendChoice::Cpu {
            match Self::load_gpu_model(model, meta, &opts, WorldEngine::latent).await {
                Ok(rt) => return Ok(rt),
                Err(e) if opts.backend == BackendChoice::Auto => fallback = Some(e),
                Err(e) => return Err(format!("WebGPU backend unavailable: {e}")),
            }
            let (cpu_model, cpu_meta) = load_latent_pair(model_bytes, vae_bytes)?;
            return Self::build_cpu_model(cpu_model, cpu_meta, &opts, fallback, WorldEngine::latent);
        }

        Self::build_cpu_model(model, meta, &opts, fallback, WorldEngine::latent)
    }

    fn build_cpu_model<W: WorldModel + 'static>(
        model: W,
        meta: WorldWeightsMeta,
        opts: &WorldLoadOptions,
        fallback: Option<String>,
        wrap: fn(RolloutEngine<SharedWorldModel<W>>) -> WorldEngine,
    ) -> Result<Self, String> {
        let precision_fallback = (opts.precision == WorldPrecisionChoice::F16)
            .then(|| "f16 inference requires GPU with shader-f16; running in f32".to_string());
        let sample_cfg = sample_config_from(&meta, opts)?;
        let seed = opts.seed.unwrap_or(0);
        let has_named_action_space = meta.action_space.is_some();
        let action_space = resolve_action_space(&meta);
        let params = model.num_parameters();
        let engine = RolloutEngine::new(SharedWorldModel::new(model), sample_cfg, seed).map_err(err)?;
        Ok(Self::from_parts(
            wrap(engine),
            Backend::Cpu,
            WorldPrecision::F32,
            None,
            fallback,
            precision_fallback,
            action_space,
            has_named_action_space,
            params,
            seed,
        ))
    }

    async fn load_gpu_model<W: WorldModel + 'static>(
        mut model: W,
        meta: WorldWeightsMeta,
        opts: &WorldLoadOptions,
        wrap: fn(RolloutEngine<SharedWorldModel<W>>) -> WorldEngine,
    ) -> Result<Self, String> {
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
        let mut engine = RolloutEngine::new(SharedWorldModel::new(model), sample_cfg, seed).map_err(err)?;

        // Probe WebGPU with a single 1-step Euler pass and async readback to compile shaders and catch
        // adapter/driver errors while `backend: "auto"` can still fall back cleanly to the CPU.
        let saved = engine.fork_state();
        let probe_action = neutral_action(&engine.model().config().action);
        let probe_cfg = SampleConfig::new(OdeSolver::Euler, 1);
        let probe_step = engine
            .step_with_config(&probe_action, &probe_cfg)
            .map_err(|e| format!("test pass failed: {e}"))?;
        let probe_tensors = prepare_download_tensors(&probe_step)?;
        download_tensors_gpu(&ctx, &probe_tensors).await.map_err(|e| format!("test pass failed: {e}"))?;
        engine.restore_state(saved).map_err(err)?;

        Ok(Self::from_parts(
            wrap(engine),
            Backend::Webgpu,
            precision,
            Some(ctx),
            None,
            precision_fallback,
            action_space,
            has_named_action_space,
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
    let (vae, _vae_meta) = load_world_vae_from_bytes(vae_bytes.to_vec()).map_err(err)?;
    let latent = LatentFlowWorldModel::new(flow, vae).map_err(err)?;
    Ok((latent, meta))
}

fn sample_config_from(meta: &WorldWeightsMeta, opts: &WorldLoadOptions) -> Result<SampleConfig, String> {
    let solver = opts.solver.unwrap_or(meta.default_solver);
    let steps = opts.denoise_steps.map_or(meta.default_denoise_steps, |s| s as usize);
    let cfg = SampleConfig::new(solver, steps);
    cfg.validate().map_err(err)?;
    Ok(cfg)
}

fn resolve_action_space(meta: &WorldWeightsMeta) -> ActionSpace {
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
