//! Pure-Rust in-browser world-model runtime behind `FoloWorld`, free of `wasm-bindgen` types so native tests
//! can verify CPU and GPU parity directly.

mod engine;
mod load;
mod options;
mod planner;
mod step;
#[cfg(test)]
mod tests;

use std::cell::RefCell;

use folo_data::world::{ActionSpace, Environment};
use folo_gpu::GpuContext;
use folo_world::{OdeSolver, RolloutState};

use self::engine::WorldEngine;
use self::planner::CachedPlanner;
pub(crate) use self::step::{neg_one_planar_to_rgba, rgb_image_to_rgba};
use crate::detector::{Backend, err, rgba_to_image};
use crate::runtime::{
    HasInFlightGen, SnapshotTable, available_threads, create_validated_shadow_env, fit_frame,
    gpu_adapter_name,
};

pub use options::{
    MAX_WORLD_PLAN_ACTION_REPEAT, MAX_WORLD_PLAN_BRANCHES, MAX_WORLD_PLAN_DENOISE_STEPS,
    MAX_WORLD_PLAN_HORIZON, MAX_WORLD_PLAN_IMAGINED_STEPS, MAX_WORLD_PLAN_ITERATIONS,
    MAX_WORLD_PLAN_NFE_WORK, WorldActionValue, WorldInfo, WorldLoadOptions, WorldNoiseMode,
    WorldPlanAndStepOutput, WorldPlanOptions, WorldPlanResult, WorldPlanStrategy, WorldPrecision,
    WorldPrecisionChoice, WorldStepOptions, WorldStepOutput,
};

/// Maximum number of live counterfactual snapshots retained by a [`WorldRuntime`].
pub const MAX_WORLD_SNAPSHOTS: usize = 64;

struct WorldSnapshot {
    state: RolloutState,
    shadow_env: Option<Box<dyn Environment>>,
    shadow_env_id: Option<String>,
}

pub(crate) struct WorldInner {
    engine: WorldEngine,
    planner: Option<CachedPlanner>,
    planner_reset_epoch: u64,
    shadow_env: Option<Box<dyn Environment>>,
    shadow_env_id: Option<String>,
    snapshots: SnapshotTable<WorldSnapshot>,
    generation: u64,
    in_flight_gen: Option<u64>,
}

impl HasInFlightGen for WorldInner {
    fn in_flight_gen_mut(&mut self) -> &mut Option<u64> {
        &mut self.in_flight_gen
    }
}

impl WorldInner {
    fn finish_state_transition(&mut self, shadow: Option<(Box<dyn Environment>, String)>) {
        self.planner_reset_epoch = self.planner_reset_epoch.wrapping_add(1);
        if let Some(p) = self.planner.as_mut() {
            p.reset_warm_start();
        }
        match shadow {
            Some((env, id)) => {
                self.shadow_env = Some(env);
                self.shadow_env_id = Some(id);
            }
            None => {
                self.shadow_env = None;
                self.shadow_env_id = None;
            }
        }
        self.generation = self.generation.wrapping_add(1);
        self.in_flight_gen = None;
    }
}

/// Stateful autoregressive world-model runtime over pixel-space (`RolloutEngine<FlowWorldModel>`) or
/// VAE latent-space (`RolloutEngine<LatentFlowWorldModel>`) models.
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
                snapshots: SnapshotTable::new(MAX_WORLD_SNAPSHOTS),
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

    /// Monotonic state generation incremented by every `reset_*` and `restore` call.
    pub fn generation(&self) -> u64 {
        self.inner.borrow().generation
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
            adapter: gpu_adapter_name(self.gpu.as_ref()),
            fallback: self.fallback.clone(),
            precision_fallback: self.precision_fallback.clone(),
            simd128: folo_core::cpu::gemm::uses_simd128(),
            threads: available_threads(),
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
        let images = frames_rgba
            .iter()
            .map(|frame| Ok(fit_frame(rgba_to_image(frame, width, height)?, target_size)))
            .collect::<Result<Vec<_>, String>>()?;
        let mut inner = self.inner.borrow_mut();
        inner.engine.reset_frames(&images, seed).map_err(err)?;
        inner.finish_state_transition(None);
        Ok(())
    }

    /// Reset the context window from any built-in pure-Rust environment in [`folo_data::world::ALL_ENV_NAMES`]
    /// (`"arena"`, `"breakout"`, `"drive"`, `"pong"`, `"snake"`, `"shooter"`, `"pacman"`, `"fps3d"`,
    /// `"flight3d"`, or `"racer3d"`), retaining a shadow [`Environment`] for optional zero-server Real vs Model
    /// stepping.
    pub fn reset_env(&self, env_id: &str, seed: u64) -> Result<Vec<u8>, String> {
        let (target_size, model_action) = {
            let inner = self.inner.borrow();
            let cfg = inner.engine.config();
            (cfg.image_size, cfg.action.clone())
        };
        let (env, fitted) = create_validated_shadow_env(
            env_id,
            target_size,
            &model_action,
            self.has_named_action_space.then_some(&self.action_space),
            None,
            seed,
        )?;
        let rgba = rgb_image_to_rgba(&fitted);
        let mut inner = self.inner.borrow_mut();
        inner.engine.reset_frames(std::slice::from_ref(&fitted), Some(seed)).map_err(err)?;
        inner.finish_state_transition(Some((env, env_id.to_ascii_lowercase())));
        Ok(rgba)
    }

    /// Snapshot the current rollout (and shadow environment, if active) in O(1), returning a handle for
    /// [`Self::restore`] and [`Self::drop_snapshot`].
    pub fn fork(&self) -> u32 {
        let mut inner = self.inner.borrow_mut();
        let snap = WorldSnapshot {
            state: inner.engine.fork_state(),
            shadow_env: inner.shadow_env.as_ref().map(|e| e.clone_box()),
            shadow_env_id: inner.shadow_env_id.clone(),
        };
        inner.snapshots.insert(snap)
    }

    /// Restore a previously forked snapshot handle without consuming it.
    pub fn restore(&self, handle: u32) -> Result<(), String> {
        let mut inner = self.inner.borrow_mut();
        let (state, shadow) = {
            let snap =
                inner.snapshots.get(handle).ok_or_else(|| format!("unknown snapshot handle {handle}"))?;
            let sh = snap
                .shadow_env
                .as_ref()
                .zip(snap.shadow_env_id.as_ref())
                .map(|(e, id)| (e.clone_box(), id.clone()));
            (snap.state.clone(), sh)
        };
        inner.engine.restore_state(state).map_err(err)?;
        inner.finish_state_transition(shadow);
        Ok(())
    }

    /// Release a previously forked snapshot handle (no-op if already dropped or unknown).
    pub fn drop_snapshot(&self, handle: u32) {
        self.inner.borrow_mut().snapshots.remove(handle);
    }
}
