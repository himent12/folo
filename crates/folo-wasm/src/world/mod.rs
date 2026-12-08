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
mod load;
mod options;
mod planner;
mod step;
#[cfg(test)]
mod tests;

use std::cell::RefCell;
use std::collections::BTreeMap;

use folo_data::world::{ActionSpace, EnvConfig, Environment, ResizeMode, create_env, resize_frame};
use folo_gpu::GpuContext;
use folo_world::{OdeSolver, RolloutState, WorldActionConfig};

use self::engine::WorldEngine;
use self::planner::CachedPlanner;
pub(crate) use self::step::{neg_one_planar_to_rgba, rgb_image_to_rgba};
use crate::detector::{Backend, err, rgba_to_image};

pub use options::{
    MAX_WORLD_PLAN_ACTION_REPEAT, MAX_WORLD_PLAN_BRANCHES, MAX_WORLD_PLAN_DENOISE_STEPS,
    MAX_WORLD_PLAN_HORIZON, MAX_WORLD_PLAN_IMAGINED_STEPS, MAX_WORLD_PLAN_ITERATIONS,
    MAX_WORLD_PLAN_NFE_WORK, WorldActionValue, WorldInfo, WorldLoadOptions, WorldNoiseMode,
    WorldPlanAndStepOutput, WorldPlanOptions, WorldPlanResult, WorldPlanStrategy, WorldPrecision,
    WorldPrecisionChoice, WorldStepOptions, WorldStepOutput,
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
    planner: Option<CachedPlanner>,
    planner_reset_epoch: u64,
    shadow_env: Option<Box<dyn Environment>>,
    shadow_env_id: Option<String>,
    snapshots: BTreeMap<u32, WorldSnapshot>,
    next_snapshot_id: u32,
    generation: u64,
    in_flight_gen: Option<u64>,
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
                planner: None,
                planner_reset_epoch: 0,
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
        inner.planner_reset_epoch = inner.planner_reset_epoch.wrapping_add(1);
        if let Some(p) = inner.planner.as_mut() {
            p.reset_warm_start();
        }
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
        inner.planner_reset_epoch = inner.planner_reset_epoch.wrapping_add(1);
        if let Some(p) = inner.planner.as_mut() {
            p.reset_warm_start();
        }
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
        inner.planner_reset_epoch = inner.planner_reset_epoch.wrapping_add(1);
        if let Some(p) = inner.planner.as_mut() {
            p.reset_warm_start();
        }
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
