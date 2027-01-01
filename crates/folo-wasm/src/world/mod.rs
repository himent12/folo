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

use folo_world::RolloutState;

use self::engine::WorldEngine;
use self::planner::CachedPlanner;
use crate::detector::{FrameFitMode, err};
use crate::runtime::{
    ClearBufferCache, HasInFlightGen, RgbaFrame, RuntimeMeta, RuntimeState, available_threads,
    create_validated_shadow_env, impl_runtime_accessors,
};
use crate::simd::{RgbaScratch, rgb_to_rgba};

pub use options::{
    MAX_WORLD_PLAN_ACTION_REPEAT, MAX_WORLD_PLAN_BRANCHES, MAX_WORLD_PLAN_DENOISE_STEPS,
    MAX_WORLD_PLAN_HORIZON, MAX_WORLD_PLAN_IMAGINED_STEPS, MAX_WORLD_PLAN_ITERATIONS,
    MAX_WORLD_PLAN_NFE_WORK, WorldActionValue, WorldInfo, WorldLoadOptions, WorldNoiseMode,
    WorldPlanAndStepOutput, WorldPlanOptions, WorldPlanResult, WorldPlanStrategy, WorldPrecision,
    WorldPrecisionChoice, WorldStepOptions, WorldStepOutput,
};

/// Maximum number of live counterfactual snapshots retained by a [`WorldRuntime`].
pub const MAX_WORLD_SNAPSHOTS: usize = 64;

pub(crate) struct WorldInner {
    engine: WorldEngine,
    planner: Option<CachedPlanner>,
    rt: RuntimeState<RolloutState>,
}

impl HasInFlightGen for WorldInner {
    fn in_flight_gen_mut(&mut self) -> &mut Option<u64> {
        &mut self.rt.in_flight_gen
    }
}

/// Stateful autoregressive world-model runtime over pixel-space (`RolloutEngine<FlowWorldModel>`) or
/// VAE latent-space (`RolloutEngine<LatentFlowWorldModel>`) models.
pub struct WorldRuntime {
    inner: RefCell<WorldInner>,
    meta: RuntimeMeta,
    _clear_cache: ClearBufferCache,
}

impl_runtime_accessors!(WorldRuntime, CachedPlanner::reset_warm_start);

impl WorldRuntime {
    fn from_parts(engine: WorldEngine, meta: RuntimeMeta) -> Self {
        Self {
            inner: RefCell::new(WorldInner {
                engine,
                planner: None,
                rt: RuntimeState::new(MAX_WORLD_SNAPSHOTS),
            }),
            meta,
            _clear_cache: ClearBufferCache,
        }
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
            action_space: self.meta.action_space.clone(),
            predict_reward: cfg.predict_reward_done,
            predict_done: cfg.predict_reward_done,
            params: self.meta.params,
            backend: self.meta.backend,
            precision: self.meta.precision,
            device: inner.engine.device().to_string(),
            adapter: self.meta.adapter(),
            fallback: self.meta.fallback.clone(),
            precision_fallback: self.meta.precision_fallback.clone(),
            simd128: folo_core::cpu::gemm::uses_simd128(),
            threads: available_threads(),
            shadow_env: inner.rt.shadow_env_id.clone(),
        }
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
        let mut scratch = RgbaScratch::default();
        let images = frames_rgba
            .iter()
            .map(|frame| {
                let frame = RgbaFrame::new(frame, width, height)?;
                Ok(frame.fit(target_size, FrameFitMode::Stretch, &mut scratch).0)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut inner = self.inner.borrow_mut();
        let inner_ref = &mut *inner;
        inner_ref.engine.reset_frames(&images, seed).map_err(err)?;
        inner_ref.rt.finish_transition_with(&mut inner_ref.planner, None, CachedPlanner::reset_warm_start);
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
            self.meta.has_named_action_space.then_some(&self.meta.action_space),
            None,
            seed,
        )?;
        let rgba = rgb_to_rgba(&fitted.data);
        let mut inner = self.inner.borrow_mut();
        let inner_ref = &mut *inner;
        inner_ref.engine.reset_frames(std::slice::from_ref(&fitted), Some(seed)).map_err(err)?;
        inner_ref.rt.finish_transition_with(
            &mut inner_ref.planner,
            Some((env, env_id.to_ascii_lowercase())),
            CachedPlanner::reset_warm_start,
        );
        Ok(rgba)
    }

    /// Snapshot the current rollout (and shadow environment, if active) in O(1), returning a handle for
    /// [`Self::restore`] and [`Self::drop_snapshot`].
    pub fn fork(&self) -> u32 {
        let mut inner = self.inner.borrow_mut();
        let state = inner.engine.fork_state();
        inner.rt.fork(state)
    }

    /// Restore a previously forked snapshot handle without consuming it.
    pub fn restore(&self, handle: u32) -> Result<(), String> {
        let mut inner = self.inner.borrow_mut();
        let inner_ref = &mut *inner;
        let (state, shadow) = inner_ref.rt.get_restore(handle, |_| Ok(()))?;
        inner_ref.engine.restore_state(state).map_err(err)?;
        inner_ref.rt.finish_transition_with(&mut inner_ref.planner, shadow, CachedPlanner::reset_warm_start);
        Ok(())
    }
}
