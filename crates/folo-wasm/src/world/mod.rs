//! Pure-Rust in-browser world-model runtime behind `FoloWorld`, free of `wasm-bindgen` types so native tests
//! can verify CPU and GPU parity directly.
//!
//! [`WorldRuntime::load`] parses a pixel-space `.folo` (`TaskKind::World`) file via
//! [`folo_world::load_world_weights_from_bytes`], while [`WorldRuntime::load_with_vae`] pairs a latent-space
//! `.folo` world model with a `.folo` (`folo.task = "world-vae"`) [`folo_world::WorldVae`] via
//! [`folo_world::load_world_vae_from_bytes`] and [`folo_world::LatentFlowWorldModel`]. Both paths select
//! WebGPU or CPU (`auto` probes WebGPU with a 1-step Euler pass and falls back to CPU on failure) and
//! optionally cast to `f16` on WebGPU when `shader-f16` is available.
//!
//! On WebGPU, frame / reward / done tensors are downloaded asynchronously through [`folo_gpu::download_async`]
//! and [`folo_gpu::download_many_async`] (never blocking the browser thread), and planar `[-1, 1]` `f32`
//! frames are packed into tight RGBA `[R, G, B, 255]` bytes ready for HTML5 `<canvas>` `ImageData`.

mod engine;
mod options;

use std::cell::RefCell;
use std::collections::BTreeMap;

use folo_core::{DType, Tensor, no_grad};
use folo_data::Image;
use folo_data::world::{Action, ActionSpace, EnvConfig, Environment, ResizeMode, create_env, resize_frame};
use folo_gpu::GpuContext;
use folo_world::{
    LatentFlowWorldModel, OdeSolver, RolloutEngine, RolloutState, RolloutStep, SampleConfig,
    WorldActionConfig, WorldModel, WorldWeightsMeta, load_world_vae_from_bytes,
    load_world_weights_from_bytes, symexp_f32,
};

use self::engine::WorldEngine;
use crate::detector::{Backend, BackendChoice, Instant, err, ms, rgba_to_image};

pub use options::{
    WorldInfo, WorldLoadOptions, WorldPrecision, WorldPrecisionChoice, WorldStepOptions, WorldStepOutput,
};

/// Maximum number of live counterfactual snapshots retained by a [`WorldRuntime`].
///
/// When [`WorldRuntime::fork`] is called at capacity, the oldest snapshot handle is evicted so GPU and WASM
/// memory stays bounded.
pub const MAX_WORLD_SNAPSHOTS: usize = 64;

struct WorldSnapshot {
    state: RolloutState,
    shadow_env: Option<Box<dyn Environment>>,
    shadow_env_id: Option<String>,
}

struct WorldInner {
    engine: WorldEngine,
    shadow_env: Option<Box<dyn Environment>>,
    shadow_env_id: Option<String>,
    snapshots: BTreeMap<u32, WorldSnapshot>,
    next_snapshot_id: u32,
    generation: u64,
    in_flight_gen: Option<u64>,
}

struct StepTxnGuard<'a> {
    inner: &'a RefCell<WorldInner>,
    generation: u64,
}

impl Drop for StepTxnGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut inner) = self.inner.try_borrow_mut()
            && inner.in_flight_gen == Some(self.generation)
        {
            inner.in_flight_gen = None;
        }
    }
}

/// Stateful autoregressive world-model runtime over pixel-space (`RolloutEngine<FlowWorldModel>`) or
/// VAE latent-space (`RolloutEngine<LatentFlowWorldModel>`) models.
///
/// Uses internal `RefCell` mutability and drops all borrows before `.await`ing GPU readbacks, matching
/// [`crate::Detector`] so JS async methods never panic on overlapping or re-entrant calls.
pub struct WorldRuntime {
    inner: RefCell<WorldInner>,
    backend: Backend,
    precision: WorldPrecision,
    gpu: Option<GpuContext>,
    fallback: Option<String>,
    precision_fallback: Option<String>,
    action_space: ActionSpace,
    has_named_action_space: bool,
    params: usize,
    default_seed: u64,
}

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

    fn build_cpu_model<W: WorldModel>(
        model: W,
        meta: WorldWeightsMeta,
        opts: &WorldLoadOptions,
        fallback: Option<String>,
        wrap: fn(RolloutEngine<W>) -> WorldEngine,
    ) -> Result<Self, String> {
        let precision_fallback = (opts.precision == WorldPrecisionChoice::F16)
            .then(|| "f16 inference requires GPU with shader-f16; running in f32".to_string());
        let sample_cfg = sample_config_from(&meta, opts)?;
        let seed = opts.seed.unwrap_or(0);
        let has_named_action_space = meta.action_space.is_some();
        let action_space = resolve_action_space(&meta);
        let params = model.num_parameters();
        let engine = RolloutEngine::new(model, sample_cfg, seed).map_err(err)?;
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

    async fn load_gpu_model<W: WorldModel>(
        mut model: W,
        meta: WorldWeightsMeta,
        opts: &WorldLoadOptions,
        wrap: fn(RolloutEngine<W>) -> WorldEngine,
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
        let mut engine = RolloutEngine::new(model, sample_cfg, seed).map_err(err)?;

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

    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        engine: WorldEngine,
        backend: Backend,
        precision: WorldPrecision,
        gpu: Option<GpuContext>,
        fallback: Option<String>,
        precision_fallback: Option<String>,
        action_space: ActionSpace,
        has_named_action_space: bool,
        params: usize,
        default_seed: u64,
    ) -> Self {
        Self {
            inner: RefCell::new(WorldInner {
                engine,
                shadow_env: None,
                shadow_env_id: None,
                snapshots: BTreeMap::new(),
                next_snapshot_id: 1,
                generation: 0,
                in_flight_gen: None,
            }),
            backend,
            precision,
            gpu,
            fallback,
            precision_fallback,
            action_space,
            has_named_action_space,
            params,
            default_seed,
        }
    }

    /// The backend in use (`Backend::Webgpu` or `Backend::Cpu`).
    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// Initial seed configured at load time (used as default when JS omits `seed`).
    pub fn default_seed(&self) -> u64 {
        self.default_seed
    }

    /// Number of currently live counterfactual snapshot handles.
    pub fn snapshot_count(&self) -> usize {
        self.inner.borrow().snapshots.len()
    }

    /// Model architecture, action space, backend, precision, and runtime diagnostics.
    pub fn info(&self) -> WorldInfo {
        let inner = self.inner.borrow();
        let cfg = inner.engine.config();
        let sc = inner.engine.sample_config();
        WorldInfo {
            arch: cfg.scale.as_str().to_string(),
            width: cfg.image_size[0],
            height: cfg.image_size[1],
            context_frames: cfg.context_len,
            latent_space: cfg.latent_space,
            memory_channels: cfg.memory_channels,
            default_solver: sc.solver,
            default_denoise_steps: sc.num_steps as u32,
            action_space: self.action_space.clone(),
            predict_reward: cfg.predict_reward_done,
            predict_done: cfg.predict_reward_done,
            params: self.params,
            backend: self.backend,
            precision: self.precision,
            device: inner.engine.device().to_string(),
            adapter: self.gpu.as_ref().map(|g| g.summary().name.clone()).filter(|n| !n.is_empty()),
            fallback: self.fallback.clone(),
            precision_fallback: self.precision_fallback.clone(),
            simd128: folo_core::cpu::gemm::uses_simd128(),
            threads: if cfg!(target_arch = "wasm32") {
                1
            } else {
                std::thread::available_parallelism().map_or(1, |n| n.get())
            },
            shadow_env: inner.shadow_env_id.clone(),
        }
    }

    /// Update the active default sampling configuration (only `Some` fields are modified).
    pub fn set_sample_config(
        &self,
        solver: Option<OdeSolver>,
        denoise_steps: Option<u32>,
        cfg_scale: Option<f32>,
    ) -> Result<(), String> {
        let opts = WorldStepOptions { solver, denoise_steps, cfg_scale };
        let mut inner = self.inner.borrow_mut();
        let next = opts.apply_to(inner.engine.sample_config())?;
        inner.engine.set_sample_config(next).map_err(err)
    }

    /// Reset the context window from one or more RGBA frames (oldest to newest, `width * height * 4` bytes
    /// each). Frames are converted to RGB and resized to the model's `image_size` if needed.
    ///
    /// Clears any active shadow built-in environment.
    pub fn reset_rgba(
        &self,
        frames_rgba: &[&[u8]],
        width: u32,
        height: u32,
        seed: Option<u64>,
    ) -> Result<(), String> {
        if frames_rgba.is_empty() {
            return Err("reset_rgba: frames cannot be empty".into());
        }
        let target_size = self.inner.borrow().engine.config().image_size;
        let mut images = Vec::with_capacity(frames_rgba.len());
        for frame in frames_rgba {
            let rgb = rgba_to_image(frame, width, height)?;
            let fitted = if [width, height] == target_size {
                rgb
            } else {
                resize_frame(&rgb, target_size, ResizeMode::Stretch)
            };
            images.push(fitted);
        }
        let mut inner = self.inner.borrow_mut();
        inner.engine.reset_frames(&images, seed).map_err(err)?;
        inner.shadow_env = None;
        inner.shadow_env_id = None;
        inner.generation = inner.generation.wrapping_add(1);
        inner.in_flight_gen = None;
        Ok(())
    }

    /// Reset the context window from a built-in pure-Rust environment (`"arena"`, `"breakout"`, or `"drive"`),
    /// retaining a shadow [`Environment`] for optional zero-server Real vs Model stepping.
    ///
    /// Rejects environments whose action space does not match the loaded model so Real and Model stepping can
    /// never desynchronize. Returns the initial frame packed as tight RGBA bytes (`width * height * 4`).
    pub fn reset_env(&self, env_id: &str, seed: u64) -> Result<Vec<u8>, String> {
        let (target_size, model_action) = {
            let inner = self.inner.borrow();
            let cfg = inner.engine.config();
            (cfg.image_size, cfg.action.clone())
        };
        let env_res = [target_size[0].max(32), target_size[1].max(32)];
        let env_cfg = EnvConfig {
            resolution: env_res,
            continuous: Some(model_action.is_continuous()),
            ..EnvConfig::default()
        };
        let mut env = create_env(env_id, env_cfg).map_err(err)?;
        let env_space = env.action_space();
        if self.has_named_action_space {
            if env_space != self.action_space {
                return Err(format!(
                    "reset_env: environment `{env_id}` action space {env_space:?} does not match model action space {:?}",
                    self.action_space
                ));
            }
        } else {
            let env_act = WorldActionConfig::from_action_space(&env_space).map_err(err)?;
            if env_act != model_action {
                return Err(format!(
                    "reset_env: environment `{env_id}` action config {env_act:?} does not match model {model_action:?}"
                ));
            }
        }
        let init = env.reset(seed);
        let fitted = if [init.frame.width, init.frame.height] == target_size {
            init.frame
        } else {
            resize_frame(&init.frame, target_size, ResizeMode::Stretch)
        };
        let rgba = rgb_image_to_rgba(&fitted);

        let mut inner = self.inner.borrow_mut();
        inner.engine.reset_frames(std::slice::from_ref(&fitted), Some(seed)).map_err(err)?;
        inner.shadow_env = Some(env);
        inner.shadow_env_id = Some(env_id.to_ascii_lowercase());
        inner.generation = inner.generation.wrapping_add(1);
        inner.in_flight_gen = None;
        Ok(rgba)
    }

    /// Monotonic state generation incremented by every `reset_*` and `restore` call.
    pub fn generation(&self) -> u64 {
        self.inner.borrow().generation
    }

    /// Advance the rollout by one step with a discrete action index (`0..num_actions`).
    pub async fn step_discrete(
        &self,
        action: u32,
        opts: WorldStepOptions,
    ) -> Result<options::WorldStepOutput, String> {
        self.step_action_at(Action::Discrete(action), opts, None).await
    }

    /// Advance the rollout by one step with a continuous action vector (`action.len() == dim`).
    pub async fn step_continuous(
        &self,
        action: &[f32],
        opts: WorldStepOptions,
    ) -> Result<options::WorldStepOutput, String> {
        self.step_action_at(Action::Continuous(action.to_vec()), opts, None).await
    }

    /// Same as [`Self::step_discrete`] / [`Self::step_continuous`], verifying that the runtime is still
    /// at `expected_gen` (captured synchronously at JS call entry) before applying the action.
    pub(crate) async fn step_action_at(
        &self,
        action: Action,
        opts: WorldStepOptions,
        expected_gen: Option<u64>,
    ) -> Result<options::WorldStepOutput, String> {
        let t0 = Instant::now();
        let (step_gen, next_state, step_num, width, height, prepared) = {
            let mut inner = self.inner.borrow_mut();
            if let Some(eg) = expected_gen
                && inner.generation != eg
            {
                return Err("step cancelled by concurrent reset or restore".into());
            }
            if inner.in_flight_gen.is_some() {
                return Err(
                    "step: another step is already in flight; await it before calling step() again".into()
                );
            }
            let sample_cfg = opts.apply_to(inner.engine.sample_config())?;
            validate_step_action(&action, &inner.engine.config().action, inner.shadow_env.as_deref())?;
            let [w, h] = inner.engine.config().image_size;
            let prev_state = inner.engine.fork_state();
            let step_out = inner.engine.step_with_config(&action, &sample_cfg).map_err(err)?;
            // Stage the next model state and immediately restore `prev_state` before any fallible prep
            // or async GPU readback, so `fork()` always sees a synchronized `(engine, shadow_env)` pair
            // and errors leave zero residual mutation.
            let next_state = inner.engine.fork_state();
            inner.engine.restore_state(prev_state).map_err(err)?;
            let prepared = prepare_download_tensors(&step_out)?;
            let step_gen = inner.generation;
            inner.in_flight_gen = Some(step_gen);
            (step_gen, next_state, step_out.step, w, h, prepared)
        };
        // Guard is constructed AFTER `inner` is released so `Drop` can always acquire `self.inner`.
        let txn = StepTxnGuard { inner: &self.inner, generation: step_gen };

        let downloaded =
            if let Some(ctx) = &self.gpu { download_tensors_gpu(ctx, &prepared).await? } else { prepared };

        let frame_vals = downloaded.frame.to_vec::<f32>().map_err(err)?;
        let rgba = neg_one_planar_to_rgba(&frame_vals, width, height)?;
        let reward = match downloaded.reward {
            Some(ref t) => {
                let v = t.to_vec::<f32>().map_err(err)?;
                let raw = v.first().copied().unwrap_or(0.0);
                Some(symexp_f32(raw))
            }
            None => None,
        };
        let done = match downloaded.done {
            Some(ref t) => {
                let v = t.to_vec::<f32>().map_err(err)?;
                if v.len() < 2 {
                    return Err(format!("done_logits expected 2 values, got {}", v.len()));
                }
                Some(v[1] > v[0])
            }
            None => None,
        };

        // Commit the staged model state and shadow environment atomically once readback & decoding succeed.
        let real = {
            let mut inner = self.inner.borrow_mut();
            if inner.generation != step_gen {
                return Err("step cancelled by concurrent reset or restore".into());
            }
            inner.engine.restore_state(next_state).map_err(err)?;
            let r = if let Some(env) = inner.shadow_env.as_mut() {
                let out = env.step(&action);
                let fitted = if [out.frame.width, out.frame.height] == [width, height] {
                    out.frame
                } else {
                    resize_frame(&out.frame, [width, height], ResizeMode::Stretch)
                };
                Some((rgb_image_to_rgba(&fitted), out.reward, out.done.is_done()))
            } else {
                None
            };
            inner.in_flight_gen = None;
            r
        };
        drop(txn);

        let (real_rgba, real_reward, real_done) = match real {
            Some((px, r, d)) => (Some(px), Some(r), Some(d)),
            None => (None, None, None),
        };

        Ok(options::WorldStepOutput {
            step: step_num,
            width,
            height,
            rgba,
            reward,
            done,
            latency_ms: ms(t0),
            real_rgba,
            real_reward,
            real_done,
        })
    }

    /// Snapshot the current rollout (and shadow environment, if active) in O(1), returning a handle for
    /// [`Self::restore`] and [`Self::drop_snapshot`].
    ///
    /// At most [`MAX_WORLD_SNAPSHOTS`] handles are kept live; if full, the oldest snapshot is evicted.
    pub fn fork(&self) -> u32 {
        let mut inner = self.inner.borrow_mut();
        if inner.snapshots.len() >= MAX_WORLD_SNAPSHOTS {
            inner.snapshots.pop_first();
        }
        let mut id = inner.next_snapshot_id;
        while id == 0 || inner.snapshots.contains_key(&id) {
            id = id.wrapping_add(1);
        }
        inner.next_snapshot_id = id.wrapping_add(1);
        if inner.next_snapshot_id == 0 {
            inner.next_snapshot_id = 1;
        }
        let snap = WorldSnapshot {
            state: inner.engine.fork_state(),
            shadow_env: inner.shadow_env.as_ref().map(|e| e.clone_box()),
            shadow_env_id: inner.shadow_env_id.clone(),
        };
        inner.snapshots.insert(id, snap);
        id
    }

    /// Restore a previously forked snapshot handle without consuming it (so the same handle can be restored
    /// repeatedly for multi-branch counterfactual rollouts).
    pub fn restore(&self, handle: u32) -> Result<(), String> {
        let mut inner = self.inner.borrow_mut();
        let (state, shadow_env, shadow_env_id) = {
            let snap =
                inner.snapshots.get(&handle).ok_or_else(|| format!("unknown snapshot handle {handle}"))?;
            (snap.state.clone(), snap.shadow_env.as_ref().map(|e| e.clone_box()), snap.shadow_env_id.clone())
        };
        inner.engine.restore_state(state).map_err(err)?;
        inner.shadow_env = shadow_env;
        inner.shadow_env_id = shadow_env_id;
        inner.generation = inner.generation.wrapping_add(1);
        inner.in_flight_gen = None;
        Ok(())
    }

    /// Release a previously forked snapshot handle (no-op if already dropped or unknown).
    pub fn drop_snapshot(&self, handle: u32) {
        self.inner.borrow_mut().snapshots.remove(&handle);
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

fn validate_step_action(
    action: &Action,
    model_act: &WorldActionConfig,
    shadow_env: Option<&dyn Environment>,
) -> Result<(), String> {
    match (model_act, action) {
        (WorldActionConfig::Discrete { num_actions }, Action::Discrete(idx)) => {
            if (*idx as usize) >= *num_actions {
                return Err(format!("step: discrete action {idx} is out of range 0..{num_actions}"));
            }
        }
        (WorldActionConfig::Continuous { dim }, Action::Continuous(vals)) => {
            if vals.len() != *dim {
                return Err(format!(
                    "step: continuous action length {} does not match model dim {dim}",
                    vals.len()
                ));
            }
            if vals.iter().any(|x| !x.is_finite()) {
                return Err("step: continuous action contains non-finite value".into());
            }
        }
        _ => {
            return Err(format!("step: action {action:?} does not match model action config {model_act:?}"));
        }
    }
    if let Some(env) = shadow_env {
        let space = env.action_space();
        if !space.contains(action) {
            return Err(format!(
                "step: action {action:?} is outside active shadow environment `{}` action space {space:?}",
                env.name()
            ));
        }
    }
    Ok(())
}

struct StepDownloadTensors {
    frame: Tensor,
    reward: Option<Tensor>,
    done: Option<Tensor>,
}

fn ensure_f32(t: &Tensor) -> Result<Tensor, String> {
    if t.dtype() == DType::F32 {
        Ok(t.clone())
    } else {
        let _g = no_grad();
        t.to_dtype(DType::F32).map_err(err)
    }
}

fn prepare_download_tensors(step: &RolloutStep) -> Result<StepDownloadTensors, String> {
    Ok(StepDownloadTensors {
        frame: ensure_f32(&step.frame)?,
        reward: step.reward_tensor.as_ref().map(ensure_f32).transpose()?,
        done: step.done_logits.as_ref().map(ensure_f32).transpose()?,
    })
}

async fn download_tensors_gpu(
    ctx: &GpuContext,
    prepared: &StepDownloadTensors,
) -> Result<StepDownloadTensors, String> {
    if prepared.reward.is_none() && prepared.done.is_none() {
        let frame = folo_gpu::download_async(ctx, &prepared.frame).await.map_err(err)?;
        return Ok(StepDownloadTensors { frame, reward: None, done: None });
    }
    let mut refs: Vec<&Tensor> = Vec::with_capacity(3);
    refs.push(&prepared.frame);
    if let Some(ref r) = prepared.reward {
        refs.push(r);
    }
    if let Some(ref d) = prepared.done {
        refs.push(d);
    }
    let mut downloaded = folo_gpu::download_many_async(ctx, &refs).await.map_err(err)?.into_iter();
    let frame = downloaded.next().expect("downloaded frame");
    let reward = prepared.reward.as_ref().map(|_| downloaded.next().expect("downloaded reward"));
    let done = prepared.done.as_ref().map(|_| downloaded.next().expect("downloaded done"));
    Ok(StepDownloadTensors { frame, reward, done })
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

/// Convert planar `[3, H, W]` `f32` pixels in `[-1.0, 1.0]` to tight RGBA `[R, G, B, 255]` bytes,
/// matching `folo_world::codec::neg_one_tensor_to_image` bit for bit on the RGB channels.
pub(crate) fn neg_one_planar_to_rgba(planar: &[f32], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let plane = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| format!("frame dimensions overflow: {width}x{height}"))?;
    let expected =
        plane.checked_mul(3).ok_or_else(|| format!("frame element count overflow: {width}x{height}x3"))?;
    if planar.len() != expected {
        return Err(format!(
            "expected {expected} planar frame values for {width}x{height}, got {}",
            planar.len()
        ));
    }
    let (r, rest) = planar.split_at(plane);
    let (g, b) = rest.split_at(plane);
    let mut rgba = vec![255u8; plane * 4];
    for i in 0..plane {
        let base = i * 4;
        rgba[base] = neg_one_to_u8(r[i]);
        rgba[base + 1] = neg_one_to_u8(g[i]);
        rgba[base + 2] = neg_one_to_u8(b[i]);
    }
    Ok(rgba)
}

#[inline]
fn neg_one_to_u8(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let u = ((v.clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0 + 0.5).floor();
    u.clamp(0.0, 255.0) as u8
}

/// Pack an interleaved RGB [`Image`] into tight RGBA (`[R, G, B, 255]`) bytes.
pub(crate) fn rgb_image_to_rgba(img: &Image) -> Vec<u8> {
    let plane = img.width as usize * img.height as usize;
    let mut rgba = vec![255u8; plane * 4];
    for (dst, src) in rgba.as_chunks_mut::<4>().0.iter_mut().zip(img.data.as_chunks::<3>().0) {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    }
    rgba
}

#[cfg(test)]
mod tests {
    use folo_world::FlowWorldModel;

    use super::*;

    #[test]
    fn neg_one_planar_to_rgba_matches_folo_world_codec() {
        let vals = vec![
            -1.0f32,
            0.0,
            1.0,
            f32::NAN, // R
            -2.0,
            0.5,
            2.0,
            f32::INFINITY, // G
            -0.5,
            -0.25,
            0.25,
            f32::NEG_INFINITY, // B
        ];
        let rgba = neg_one_planar_to_rgba(&vals, 2, 2).unwrap();
        let t = Tensor::from_vec(vals, [1, 3, 2, 2]).unwrap();
        let img = folo_world::neg_one_tensor_to_image(&t).unwrap();
        assert_eq!(rgba.len(), 16);
        for i in 0..4 {
            assert_eq!(&rgba[i * 4..i * 4 + 3], &img.data[i * 3..i * 3 + 3]);
            assert_eq!(rgba[i * 4 + 3], 255);
        }
        assert!(neg_one_planar_to_rgba(&[0.0; 11], 2, 2).is_err());
    }

    #[test]
    fn world_options_validate_edge_cases() {
        assert!(WorldLoadOptions::default().validate().is_ok());
        assert!(WorldLoadOptions { denoise_steps: Some(0), ..Default::default() }.validate().is_err());

        let base = SampleConfig::default();
        assert!(WorldStepOptions::default().apply_to(&base).is_ok());
        assert!(WorldStepOptions { denoise_steps: Some(0), ..Default::default() }.apply_to(&base).is_err());
        assert!(WorldStepOptions { cfg_scale: Some(-0.1), ..Default::default() }.apply_to(&base).is_err());
        assert!(
            WorldStepOptions { cfg_scale: Some(f32::NAN), ..Default::default() }.apply_to(&base).is_err()
        );
        assert!(
            WorldStepOptions { cfg_scale: Some(f32::INFINITY), ..Default::default() }
                .apply_to(&base)
                .is_err()
        );
        let applied =
            WorldStepOptions { solver: Some(OdeSolver::Heun), denoise_steps: Some(2), cfg_scale: Some(1.5) }
                .apply_to(&base)
                .unwrap();
        assert_eq!((applied.solver, applied.num_steps, applied.cfg_scale), (OdeSolver::Heun, 2, 1.5));
    }

    #[test]
    fn step_txn_generation_and_in_flight_guard_work_cleanly() {
        let mut rng = folo_core::rng::Rng::seed(1);
        let cfg = folo_world::WorldModelConfig::new(
            folo_world::WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: 9 },
        );
        let model = FlowWorldModel::new(cfg.clone(), &mut rng).unwrap();
        let arena_space = create_env("arena", EnvConfig { resolution: [32, 32], ..Default::default() })
            .unwrap()
            .action_space();
        let meta = WorldWeightsMeta::new(cfg, OdeSolver::Euler, 1, Some(arena_space)).unwrap();
        let bytes = folo_world::write_world_weights_to_bytes(&model, &meta, None).unwrap();
        let rt = pollster::block_on(WorldRuntime::load(
            bytes,
            WorldLoadOptions { backend: BackendChoice::Cpu, denoise_steps: Some(1), ..Default::default() },
        ))
        .unwrap();
        rt.reset_env("arena", 7).unwrap();

        // 1. Stale `expected_gen` (simulating a same-turn reset/restore after JS step() entry) cancels cleanly.
        let gen0 = rt.generation();
        rt.reset_env("arena", 8).unwrap();
        let stale = pollster::block_on(rt.step_action_at(
            Action::Discrete(1),
            WorldStepOptions::default(),
            Some(gen0),
        ))
        .unwrap_err();
        assert!(stale.contains("cancelled"), "{stale}");
        assert_eq!(rt.inner.borrow().engine.state().step, 0);
        assert_eq!(rt.inner.borrow().in_flight_gen, None);

        // 2. While `in_flight_gen` is active, an overlapping `step` is rejected, and dropping `StepTxnGuard`
        //    clears `in_flight_gen` cleanly so subsequent steps succeed.
        let gen1 = rt.generation();
        rt.inner.borrow_mut().in_flight_gen = Some(gen1);
        {
            let _guard = StepTxnGuard { inner: &rt.inner, generation: gen1 };
            let overlap = pollster::block_on(rt.step_discrete(1, WorldStepOptions::default())).unwrap_err();
            assert!(overlap.contains("already in flight"), "{overlap}");
            // `fork()` while a step is in flight captures the pre-step consistent pair (step 0).
            let h = rt.fork();
            assert_eq!(rt.inner.borrow().snapshots.get(&h).unwrap().state.step, 0);
            rt.drop_snapshot(h);
        }
        assert_eq!(rt.inner.borrow().in_flight_gen, None);
        let ok = pollster::block_on(rt.step_discrete(1, WorldStepOptions::default())).unwrap();
        assert_eq!(ok.step, 1);
    }
}
