//! Pure-Rust in-browser FOLO-Omni unified Vision + World runtime behind `FoloOmni`, free of
//! `wasm-bindgen` types so native tests can verify CPU and GPU parity directly.
//!
//! [`OmniRuntime::load_from_bytes`] / [`OmniRuntime::load`] parses a `.folo` (`folo.task = "omni"`)
//! file via [`folo_omni::load_omni_weights_from_bytes`] (optionally paired with a `world-vae` `.folo`
//! via `options.vae_bytes` for latent-space [`folo_omni::LatentOmniModel`] checkpoints), selects WebGPU
//! or CPU (`auto` probes WebGPU with a 1-step Euler pass and async readback, falling back to CPU on
//! failure), and supports optional `f16` WebGPU weights when `shader-f16` is available.
//!
//! On WebGPU, frame / reward / done / detection-head tensors are downloaded asynchronously through
//! [`folo_gpu::download_many_async`] (never issuing blocking readbacks on `wasm32`), and planar
//! `[-1, 1]` `f32` frames are packed into tight RGBA `[R, G, B, 255]` bytes ready for HTML5 `<canvas>`.

mod engine;
mod load;
mod options;
mod planner;
mod step;
mod temporal;

use std::cell::RefCell;
use std::collections::BTreeMap;

use folo_core::rng::Rng;
use folo_data::world::{Action, ActionSpace, EnvConfig, Environment, ResizeMode, create_env, resize_frame};
use folo_gpu::GpuContext;
use folo_nn::Module;
use folo_omni::{
    OmniActorCritic, OmniActorCriticConfig, OmniActorCriticMeta, OmniRolloutState,
    load_omni_actor_critic_from_bytes,
};
use folo_world::{OdeSolver, WorldActionConfig};

use self::engine::{CachedOmniPlanner, OmniEngine};
use self::step::detections_to_scored_boxes;
use self::temporal::{GpuTemporalState, init_gpu_temporal_state};
use crate::detector::{Backend, Instant, err, ms, rgba_to_image};
use crate::world::{WorldPrecision, WorldStepOptions, rgb_image_to_rgba};

pub use options::{
    MAX_OMNI_SNAPSHOTS_CAP, OmniDetectOutput, OmniInfo, OmniLoadOptions, OmniPlanAndStepOutput,
    OmniPlanOptions, OmniPolicyInfo, OmniResetOutput, OmniStepOptions, OmniStepOutput, OmniTemporalOptions,
    OmniTemporalOutput,
};

/// Default maximum number of live counterfactual snapshots retained by an [`OmniRuntime`]
/// (matching [`crate::MAX_WORLD_SNAPSHOTS`]).
///
/// When [`OmniRuntime::fork_snapshot`] is called at capacity, the oldest snapshot handle is evicted so
/// GPU and WASM memory stays bounded.
pub const MAX_OMNI_SNAPSHOTS: usize = 64;

struct ResetInitData {
    detections: Vec<folo_api::ScoredBox>,
    anticipated_detections: Vec<folo_api::ScoredBox>,
    reward: Option<f32>,
    done_prob: Option<f32>,
}

struct OmniSnapshot {
    rollout_state: OmniRolloutState,
    shadow_env: Option<Box<dyn Environment>>,
    shadow_env_id: Option<String>,
}

struct OmniInner {
    engine: OmniEngine,
    policy: Option<OmniActorCritic>,
    policy_action_space: Option<ActionSpace>,
    planner: Option<CachedOmniPlanner>,
    planner_reset_epoch: u64,
    gpu_temporal: Option<GpuTemporalState>,
    shadow_env: Option<Box<dyn Environment>>,
    shadow_env_id: Option<String>,
    snapshots: BTreeMap<u32, OmniSnapshot>,
    max_snapshots: usize,
    next_snapshot_id: u32,
    generation: u64,
    in_flight_gen: Option<u64>,
}

/// Stateful unified Vision + World runtime over pixel-space (`FoloOmniModel`) or VAE latent-space
/// (`LatentOmniModel`) models, combining [`folo_omni::OmniRolloutEngine`],
/// [`folo_omni::TemporalDetectEngine`], [`folo_omni::OmniPlanner`], an optional shadow [`Environment`]
/// for Real vs Model split-screen, and a bounded O(1) counterfactual snapshot table.
///
/// Uses internal `RefCell` mutability and drops all borrows before `.await`ing GPU readbacks, matching
/// [`crate::WorldRuntime`] so JS async calls never panic on overlapping or re-entrant invocations.
pub struct OmniRuntime {
    inner: RefCell<OmniInner>,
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

impl OmniRuntime {
    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        engine: OmniEngine,
        backend: Backend,
        precision: WorldPrecision,
        gpu: Option<GpuContext>,
        fallback: Option<String>,
        precision_fallback: Option<String>,
        action_space: ActionSpace,
        has_named_action_space: bool,
        params: usize,
        default_seed: u64,
        max_snapshots: usize,
    ) -> Self {
        Self {
            inner: RefCell::new(OmniInner {
                engine,
                policy: None,
                policy_action_space: None,
                planner: None,
                planner_reset_epoch: 0,
                gpu_temporal: None,
                shadow_env: None,
                shadow_env_id: None,
                snapshots: BTreeMap::new(),
                max_snapshots: max_snapshots.max(1),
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

    /// Active execution backend (`Backend::Webgpu` or `Backend::Cpu`).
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

    /// Monotonic state generation incremented by every `reset_*` and `restore_snapshot` call.
    pub fn generation(&self) -> u64 {
        self.inner.borrow().generation
    }

    /// Active action space used for policy sampling, planning, and diagnostics.
    ///
    /// When the omni checkpoint omits a named `action_space` metadata entry, an attached policy's
    /// validated [`ActionSpace`] (including exact continuous `[low, high]` bounds) takes precedence
    /// over the synthetic default bounds so actions are never silently rescaled to `[-1, 1]`.
    fn effective_action_space<'a>(&'a self, inner: &'a OmniInner) -> &'a ActionSpace {
        if self.has_named_action_space {
            &self.action_space
        } else {
            inner.policy_action_space.as_ref().unwrap_or(&self.action_space)
        }
    }

    /// Model architecture, capabilities, action space, backend, precision, and runtime diagnostics.
    pub fn info(&self) -> OmniInfo {
        let inner = self.inner.borrow();
        let cfg = inner.engine.omni_config();
        let sc = inner.engine.sample_config();
        OmniInfo {
            backend: self.backend,
            device: inner.engine.device().to_string(),
            adapter: self.gpu.as_ref().map(|g| g.summary().name.clone()).filter(|n| !n.is_empty()),
            fallback: self.fallback.clone(),
            precision: self.precision,
            precision_fallback: self.precision_fallback.clone(),
            arch: cfg.scale.as_str().to_string(),
            scale: cfg.scale.to_api_scale().as_str().to_string(),
            width: cfg.image_size[0] as u32,
            height: cfg.image_size[1] as u32,
            num_classes: cfg.num_classes,
            class_names: cfg.class_names.clone(),
            context_len: cfg.context_len,
            memory_channels: cfg.memory_channels,
            has_reward_done: cfg.predict_reward_done,
            has_iou_head: cfg.iou_head,
            has_o2o: cfg.o2o_head,
            latent_space: cfg.latent_space,
            object_prior: cfg.object_prior,
            predictive_fusion: cfg.predictive_fusion,
            action_space: self.effective_action_space(&inner).clone(),
            params: self.params,
            simd128: folo_core::cpu::gemm::uses_simd128(),
            threads: if cfg!(target_arch = "wasm32") {
                1
            } else {
                std::thread::available_parallelism().map_or(1, |n| n.get())
            },
            default_solver: sc.solver,
            default_denoise_steps: sc.num_steps as u32,
            shadow_env: inner.shadow_env_id.clone(),
            supports_planning: !(cfg!(target_arch = "wasm32") && self.gpu.is_some()),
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

    /// Clear any cached MPC planner warm-start distribution and reset the planner step counter.
    pub fn reset_planner(&self) {
        let mut inner = self.inner.borrow_mut();
        inner.planner_reset_epoch = inner.planner_reset_epoch.wrapping_add(1);
        if let Some(p) = inner.planner.as_mut() {
            p.reset_warm_start();
        }
    }

    /// Load a v1 (`LegacyPool + V-critic`) or v2 (`GeoSpatial + SimNorm + Q-critic`)
    /// `folo.task = "omni-rl"` [`OmniActorCritic`] policy from `.folo` bytes and attach it to this
    /// runtime (for both direct [`Self::select_policy_action`] inference and TD-MPC2 Policy-Guided
    /// [`Self::plan`] / [`Self::plan_and_step`]).
    pub fn load_policy_from_bytes(&self, bytes: &[u8]) -> Result<OmniActorCriticMeta, String> {
        let mut inner = self.inner.borrow_mut();
        let dev = inner.engine.device();
        let (ac, meta) = load_omni_actor_critic_from_bytes(bytes.to_vec(), dev).map_err(err)?;
        let mcfg = inner.engine.omni_config();
        let expected_dim = OmniActorCriticConfig::feature_dim_for_model_mode(mcfg, meta.config.feature_mode);
        if meta.config.feature_dim != expected_dim {
            return Err(format!(
                "load_policy_from_bytes: policy feature_dim ({}) != model feature_dim ({expected_dim}) for feature_mode {:?}",
                meta.config.feature_dim, meta.config.feature_mode
            ));
        }
        if meta.config.action != mcfg.action {
            return Err(format!(
                "load_policy_from_bytes: policy action ({:?}) != model action ({:?})",
                meta.config.action, mcfg.action
            ));
        }
        let policy_act_cfg = WorldActionConfig::from_action_space(&meta.action_space).map_err(err)?;
        if policy_act_cfg != mcfg.action {
            return Err(format!(
                "load_policy_from_bytes: policy action space {:?} does not match model action {:?}",
                meta.action_space, mcfg.action
            ));
        }
        if self.has_named_action_space {
            if meta.action_space != self.action_space {
                return Err(format!(
                    "load_policy_from_bytes: policy action space {:?} != model action space {:?}",
                    meta.action_space, self.action_space
                ));
            }
        } else if let Some(ref env) = inner.shadow_env {
            let env_space = env.action_space();
            if meta.action_space != env_space {
                return Err(format!(
                    "load_policy_from_bytes: policy action space {:?} != active shadow environment `{}` action space {env_space:?}",
                    meta.action_space,
                    env.name()
                ));
            }
        }
        ac.eval();
        let new_policy_space = (!self.has_named_action_space).then(|| meta.action_space.clone());
        let space_changed = !self.has_named_action_space && inner.policy_action_space != new_policy_space;
        if !space_changed && let Some(p) = inner.planner.as_mut() {
            let ac_clone = ac.clone_weights().map_err(err)?;
            p.set_actor_critic(Some(ac_clone)).map_err(err)?;
            p.reset_warm_start();
        }
        if space_changed {
            inner.planner = None;
        }
        inner.policy = Some(ac);
        inner.policy_action_space = new_policy_space;
        inner.planner_reset_epoch = inner.planner_reset_epoch.wrapping_add(1);
        Ok(meta)
    }

    /// Detach any currently loaded [`OmniActorCritic`] policy from this runtime and cached planner.
    pub fn clear_policy(&self) {
        let mut inner = self.inner.borrow_mut();
        inner.policy = None;
        let space_changed = !self.has_named_action_space && inner.policy_action_space.take().is_some();
        inner.planner_reset_epoch = inner.planner_reset_epoch.wrapping_add(1);
        if space_changed {
            inner.planner = None;
        } else if let Some(p) = inner.planner.as_mut() {
            let _ = p.set_actor_critic(None);
            p.reset_warm_start();
        }
    }

    /// Whether an [`OmniActorCritic`] policy is currently loaded on this runtime.
    pub fn has_policy(&self) -> bool {
        self.inner.borrow().policy.is_some()
    }

    /// Select an action directly from the attached [`OmniActorCritic`] policy (supporting both v1
    /// `LegacyPool` and v2 `GeoSpatial + SimNorm + Q-Critic` policies) using the current rollout state.
    pub fn select_policy_action(&self, greedy: bool, seed: u64) -> Result<Action, String> {
        #[cfg(target_arch = "wasm32")]
        if self.gpu.is_some() {
            return Err(
                "select_policy_action: synchronous policy readback is unsupported on wasm32 WebGPU; load with { backend: \"cpu\" }"
                    .into(),
            );
        }
        let inner = self.inner.borrow();
        let ac = inner
            .policy
            .as_ref()
            .ok_or_else(|| "select_policy_action: no omni-rl policy is loaded".to_string())?;
        let mut rng = Rng::seed(seed);
        ac.select_action(
            inner.engine.omni_model(),
            inner.engine.rollout_state(),
            self.effective_action_space(&inner),
            greedy,
            &mut rng,
        )
        .map_err(err)
    }

    /// Reset BOTH rollout and temporal engines from a built-in pure-Rust environment (`"arena"`,
    /// `"breakout"`, or `"drive"`), retaining a shadow [`Environment`] for Real vs Model split-screen.
    ///
    /// Returns the initial RGBA frame and initial detections (on `wasm32` WebGPU, synchronous reset
    /// initializes GPU rollout and temporal prior state without blocking and returns empty detection
    /// lists; call `detect_rgba` or `detect_next_rgba` for async WebGPU detection readbacks).
    pub fn reset_env(&self, env_name: &str, seed: u64) -> Result<OmniResetOutput, String> {
        let t0 = Instant::now();
        let (target_size, model_action) = {
            let inner = self.inner.borrow();
            let cfg = inner.engine.world_config();
            (cfg.image_size, cfg.action.clone())
        };
        let env_res = [target_size[0].max(32), target_size[1].max(32)];
        let env_cfg = EnvConfig {
            resolution: env_res,
            continuous: Some(model_action.is_continuous()),
            ..EnvConfig::default()
        };
        let mut env = create_env(env_name, env_cfg).map_err(err)?;
        let env_space = env.action_space();
        if self.has_named_action_space {
            if env_space != self.action_space {
                return Err(format!(
                    "reset_env: environment `{env_name}` action space {env_space:?} does not match model action space {:?}",
                    self.action_space
                ));
            }
        } else {
            let env_act = WorldActionConfig::from_action_space(&env_space).map_err(err)?;
            if env_act != model_action {
                return Err(format!(
                    "reset_env: environment `{env_name}` action config {env_act:?} does not match model {model_action:?}"
                ));
            }
            if let Some(ref policy_space) = self.inner.borrow().policy_action_space
                && env_space != *policy_space
            {
                return Err(format!(
                    "reset_env: environment `{env_name}` action space {env_space:?} does not match loaded policy action space {policy_space:?}"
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
        let shadow_id = env_name.to_ascii_lowercase();

        let init_data = self.commit_reset(&fitted, seed, Some((env, shadow_id.clone())))?;

        Ok(OmniResetOutput {
            width: target_size[0],
            height: target_size[1],
            rgba,
            detections: init_data.detections,
            anticipated_detections: init_data.anticipated_detections,
            reward: init_data.reward,
            done_prob: init_data.done_prob,
            shadow_env: Some(shadow_id),
            timing_ms: ms(t0),
        })
    }

    /// Reset BOTH rollout and temporal engines from an RGBA frame (`width * height * 4` bytes).
    /// Clears any active shadow environment and returns the fitted RGBA frame and initial detections.
    pub fn reset_rgba(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        seed: u64,
    ) -> Result<OmniResetOutput, String> {
        let t0 = Instant::now();
        let rgb = rgba_to_image(rgba, width, height)?;
        let target_size = self.inner.borrow().engine.world_config().image_size;
        let fitted = if [width, height] == target_size {
            rgb
        } else {
            resize_frame(&rgb, target_size, ResizeMode::Stretch)
        };
        let out_rgba = rgb_image_to_rgba(&fitted);

        let init_data = self.commit_reset(&fitted, seed, None)?;

        Ok(OmniResetOutput {
            width: target_size[0],
            height: target_size[1],
            rgba: out_rgba,
            detections: init_data.detections,
            anticipated_detections: init_data.anticipated_detections,
            reward: init_data.reward,
            done_prob: init_data.done_prob,
            shadow_env: None,
            timing_ms: ms(t0),
        })
    }

    fn commit_reset(
        &self,
        fitted: &folo_data::Image,
        seed: u64,
        shadow: Option<(Box<dyn Environment>, String)>,
    ) -> Result<ResetInitData, String> {
        let mut inner = self.inner.borrow_mut();
        let prev_rollout = inner.engine.fork_rollout_state();
        inner.engine.reset_rollout_frames(std::slice::from_ref(fitted), Some(seed)).map_err(err)?;

        let class_names = inner.engine.omni_config().class_names.clone();
        let (init_data, new_gpu_temporal) = if self.gpu.is_some() {
            match init_gpu_temporal_state(&inner.engine, fitted, seed) {
                Ok((gpu_state, init_dets, init_ant, reward, done_prob)) => (
                    ResetInitData {
                        detections: detections_to_scored_boxes(&init_dets, &class_names),
                        anticipated_detections: detections_to_scored_boxes(&init_ant, &class_names),
                        reward,
                        done_prob,
                    },
                    Some(gpu_state),
                ),
                Err(e) => {
                    let _ = inner.engine.restore_rollout_state(&prev_rollout);
                    return Err(e);
                }
            }
        } else {
            match inner.engine.reset_temporal_cpu(fitted, seed) {
                Ok(tout) => (
                    ResetInitData {
                        detections: detections_to_scored_boxes(&tout.detections, &class_names),
                        anticipated_detections: detections_to_scored_boxes(
                            &tout.anticipated_detections,
                            &class_names,
                        ),
                        reward: tout.reward,
                        done_prob: tout.done_prob,
                    },
                    None,
                ),
                Err(e) => {
                    let _ = inner.engine.restore_rollout_state(&prev_rollout);
                    return Err(err(e));
                }
            }
        };

        inner.gpu_temporal = new_gpu_temporal;
        inner.planner_reset_epoch = inner.planner_reset_epoch.wrapping_add(1);
        if let Some(p) = inner.planner.as_mut() {
            p.reset_warm_start();
        }
        match shadow {
            Some((env, id)) => {
                inner.shadow_env = Some(env);
                inner.shadow_env_id = Some(id);
            }
            None => {
                inner.shadow_env = None;
                inner.shadow_env_id = None;
            }
        }
        inner.generation = inner.generation.wrapping_add(1);
        inner.in_flight_gen = None;
        Ok(init_data)
    }

    /// Snapshot the current rollout state (and active shadow environment) in O(1), returning a handle
    /// for [`Self::restore_snapshot`] and [`Self::drop_snapshot`].
    ///
    /// At most `max_snapshots` handles (default [`MAX_OMNI_SNAPSHOTS`] = 64) are retained; when full,
    /// the oldest handle is evicted so GPU/WASM memory remains bounded.
    pub fn fork_snapshot(&self) -> Result<u32, String> {
        let mut inner = self.inner.borrow_mut();
        while inner.snapshots.len() >= inner.max_snapshots {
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
        let snap = OmniSnapshot {
            rollout_state: inner.engine.fork_rollout_state(),
            shadow_env: inner.shadow_env.as_ref().map(|e| e.clone_box()),
            shadow_env_id: inner.shadow_env_id.clone(),
        };
        inner.snapshots.insert(id, snap);
        Ok(id)
    }

    /// Restore a previously forked snapshot handle without consuming it (enabling repeated
    /// multi-branch counterfactual rollouts from the same branch point).
    pub fn restore_snapshot(&self, id: u32) -> Result<(), String> {
        let mut inner = self.inner.borrow_mut();
        let (state, shadow_env, shadow_env_id) = {
            let snap = inner.snapshots.get(&id).ok_or_else(|| format!("unknown snapshot handle {id}"))?;
            if !self.has_named_action_space
                && let (Some(env), Some(policy_space)) =
                    (snap.shadow_env.as_ref(), inner.policy_action_space.as_ref())
            {
                let env_space = env.action_space();
                if env_space != *policy_space {
                    let env_name = snap.shadow_env_id.as_deref().unwrap_or(env.name());
                    return Err(format!(
                        "restore_snapshot: snapshot shadow environment `{env_name}` action space {env_space:?} does not match loaded policy action space {policy_space:?}"
                    ));
                }
            }
            (
                snap.rollout_state.clone(),
                snap.shadow_env.as_ref().map(|e| e.clone_box()),
                snap.shadow_env_id.clone(),
            )
        };
        inner.engine.restore_rollout_state(&state).map_err(err)?;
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

    /// Release a previously forked snapshot handle (no-op if unknown or already dropped).
    pub fn drop_snapshot(&self, id: u32) {
        self.inner.borrow_mut().snapshots.remove(&id);
    }
}
