//! Byte loading for pixel-space and `WorldVae` latent-space FOLO-Omni models, plus WebGPU vs CPU
//! backend placement with a 1-step Euler async-readback probe.

use folo_core::DType;
use folo_data::world::{Action, ActionSpace};
use folo_gpu::GpuContext;
use folo_omni::{
    LatentOmniModel, OmniModel, OmniRolloutEngine, OmniWeightsMeta, load_omni_weights_from_bytes,
};
use folo_world::{OdeSolver, SampleConfig, WorldActionConfig, WorldModel, load_world_vae_from_bytes};

use super::OmniRuntime;
use super::engine::{OmniEngine, SharedOmniModel};
use super::options::OmniLoadOptions;
use super::runtime::probe_rollout_step_gpu;
use crate::detector::{Backend, BackendChoice, err};
use crate::world::{WorldPrecision, WorldPrecisionChoice};

impl OmniRuntime {
    /// Parse a `.folo` (`folo.task = "omni"`) file from borrowed bytes, place [`folo_omni::FoloOmniModel`]
    /// (or paired [`LatentOmniModel`] when `opts.vae_bytes` is supplied) on WebGPU or CPU, and construct
    /// a ready-to-use [`OmniRuntime`].
    pub async fn load_from_bytes(bytes: &[u8], opts: OmniLoadOptions) -> Result<Self, String> {
        Self::load(bytes.to_vec(), opts).await
    }

    /// Parse a `.folo` (`folo.task = "omni"`) file from owned bytes onto WebGPU or CPU.
    ///
    /// Rejects latent-space models (`latent_space = true`) without `opts.vae_bytes` and rejects
    /// pixel-space models (`latent_space = false`) when `opts.vae_bytes` is unexpectedly provided.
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

        let mut fallback = None;
        if opts.backend != BackendChoice::Cpu {
            match Self::load_gpu_model(model, meta, &opts, OmniEngine::pixel).await {
                Ok(rt) => return Ok(rt),
                Err(e) if opts.backend == BackendChoice::Auto => fallback = Some(e),
                Err(e) => return Err(format!("WebGPU backend unavailable: {e}")),
            }
            let raw = fallback_bytes.expect("fallback bytes preserved for Auto backend");
            let (cpu_model, cpu_meta) = load_omni_weights_from_bytes(raw).map_err(err)?;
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

        let mut fallback = None;
        if opts.backend != BackendChoice::Cpu {
            match Self::load_gpu_model(model, meta, opts, OmniEngine::latent).await {
                Ok(rt) => return Ok(rt),
                Err(e) if opts.backend == BackendChoice::Auto => fallback = Some(e),
                Err(e) => return Err(format!("WebGPU backend unavailable: {e}")),
            }
            let (cpu_model, cpu_meta) = load_latent_omni_pair(model_bytes, vae_bytes)?;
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

        // Probe WebGPU with a single 1-step Euler rollout + async readback to compile shaders and
        // catch adapter/driver errors while `backend: "auto"` can still fall back cleanly to CPU.
        {
            let mut probe_engine = OmniRolloutEngine::new(shared.clone(), sample_cfg, seed).map_err(err)?;
            let probe_action = neutral_action(&probe_engine.model().config().action);
            let probe_cfg = SampleConfig::new(OdeSolver::Euler, 1);
            let probe_step = probe_engine
                .step_with_config(&probe_action, &probe_cfg)
                .map_err(|e| format!("test pass failed: {e}"))?;
            probe_rollout_step_gpu(&ctx, &probe_step).await.map_err(|e| format!("test pass failed: {e}"))?;
        }

        let engine = wrap(shared, sample_cfg, seed).map_err(err)?;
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
