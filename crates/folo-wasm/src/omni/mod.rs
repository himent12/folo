//! Pure-Rust in-browser FOLO-Omni unified Vision + World runtime behind `FoloOmni`, free of
//! `wasm-bindgen` types so native tests can verify CPU and GPU parity directly.

mod anticipate;
mod engine;
mod load;
mod options;
mod planner;
mod step;
mod temporal;

use std::cell::RefCell;

use folo_core::rng::Rng;
use folo_data::world::{Action, ActionSpace, Environment};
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
use crate::runtime::{
    FrameFit, HasInFlightGen, SnapshotTable, available_threads, create_validated_shadow_env, fit_frame,
    gpu_adapter_name, validate_finite_opt_f32, validate_finite_opt_prob,
};
use crate::world::{WorldPrecision, WorldStepOptions, rgb_image_to_rgba};

pub use options::{
    MAX_OMNI_ANTICIPATE_EVALS, MAX_OMNI_ANTICIPATE_HORIZON, MAX_OMNI_SNAPSHOTS_CAP, OmniAnticipateOptions,
    OmniAnticipateOutput, OmniAnticipatedStep, OmniDetectOutput, OmniInfo, OmniLoadOptions,
    OmniPlanAndStepOutput, OmniPlanOptions, OmniPolicyInfo, OmniResetOutput, OmniStepOptions, OmniStepOutput,
    OmniTemporalOptions, OmniTemporalOutput,
};

/// Default maximum number of live counterfactual snapshots retained by an [`OmniRuntime`].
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

pub(crate) struct OmniInner {
    engine: OmniEngine,
    policy: Option<OmniActorCritic>,
    policy_action_space: Option<ActionSpace>,
    planner: Option<CachedOmniPlanner>,
    planner_reset_epoch: u64,
    gpu_temporal: Option<GpuTemporalState>,
    temporal_initialized: bool,
    last_temporal_fit: Option<FrameFit>,
    shadow_env: Option<Box<dyn Environment>>,
    shadow_env_id: Option<String>,
    snapshots: SnapshotTable<OmniSnapshot>,
    generation: u64,
    in_flight_gen: Option<u64>,
}

impl HasInFlightGen for OmniInner {
    fn in_flight_gen_mut(&mut self) -> &mut Option<u64> {
        &mut self.in_flight_gen
    }
}

impl OmniInner {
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

/// Stateful unified Vision + World runtime over pixel-space (`FoloOmniModel`) or VAE latent-space
/// (`LatentOmniModel`) models.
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
                temporal_initialized: false,
                last_temporal_fit: None,
                shadow_env: None,
                shadow_env_id: None,
                snapshots: SnapshotTable::new(max_snapshots),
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
            adapter: gpu_adapter_name(self.gpu.as_ref()),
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
            threads: available_threads(),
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

    /// Load a v1 or v2 `folo.task = "omni-rl"` [`OmniActorCritic`] policy from `.folo` bytes and
    /// attach it to this runtime.
    pub fn load_policy_from_bytes(&self, bytes: &[u8]) -> Result<OmniActorCriticMeta, String> {
        let mut inner = self.inner.borrow_mut();
        let (ac, meta) =
            load_omni_actor_critic_from_bytes(bytes.to_vec(), inner.engine.device()).map_err(err)?;
        let mcfg = inner.engine.omni_config();
        let expected_dim = OmniActorCriticConfig::feature_dim_for_model_mode(mcfg, meta.config.feature_mode);
        if meta.config.feature_dim != expected_dim {
            return Err(format!(
                "load_policy_from_bytes: policy feature_dim ({}) != model feature_dim ({expected_dim}) for feature_mode {:?}",
                meta.config.feature_dim, meta.config.feature_mode
            ));
        }
        if meta.config.action != mcfg.action
            || WorldActionConfig::from_action_space(&meta.action_space).map_err(err)? != mcfg.action
        {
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
        } else if let Some(ref env) = inner.shadow_env
            && meta.action_space != env.action_space()
        {
            return Err(format!(
                "load_policy_from_bytes: policy action space {:?} != active shadow environment `{}` action space {:?}",
                meta.action_space,
                env.name(),
                env.action_space()
            ));
        }
        ac.eval();
        let new_policy_space = (!self.has_named_action_space).then(|| meta.action_space.clone());
        let space_changed = !self.has_named_action_space && inner.policy_action_space != new_policy_space;
        if space_changed {
            inner.planner = None;
        } else if let Some(p) = inner.planner.as_mut() {
            p.set_actor_critic(Some(ac.clone_weights().map_err(err)?)).map_err(err)?;
            p.reset_warm_start();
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

    /// Select an action directly from the attached [`OmniActorCritic`] policy using the current rollout state.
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
    pub fn reset_env(&self, env_name: &str, seed: u64) -> Result<OmniResetOutput, String> {
        let t0 = Instant::now();
        let (target_size, model_action, policy_space) = {
            let inner = self.inner.borrow();
            let cfg = inner.engine.world_config();
            (cfg.image_size, cfg.action.clone(), inner.policy_action_space.clone())
        };
        let (env, fitted) = create_validated_shadow_env(
            env_name,
            target_size,
            &model_action,
            self.has_named_action_space.then_some(&self.action_space),
            policy_space.as_ref(),
            seed,
        )?;
        let rgba = rgb_image_to_rgba(&fitted);
        let shadow_id = env_name.to_ascii_lowercase();
        let init_data = self.commit_reset(&fitted, seed, Some((env, shadow_id.clone())))?;
        Ok(build_reset_output(target_size, rgba, init_data, Some(shadow_id), ms(t0)))
    }

    /// Reset BOTH rollout and temporal engines from an RGBA frame (`width * height * 4` bytes).
    pub fn reset_rgba(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        seed: u64,
    ) -> Result<OmniResetOutput, String> {
        let t0 = Instant::now();
        let target_size = self.inner.borrow().engine.world_config().image_size;
        let fitted = fit_frame(rgba_to_image(rgba, width, height)?, target_size);
        let out_rgba = rgb_image_to_rgba(&fitted);
        let init_data = self.commit_reset(&fitted, seed, None)?;
        Ok(build_reset_output(target_size, out_rgba, init_data, None, ms(t0)))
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
        let res = if self.gpu.is_some() {
            init_gpu_temporal_state(&inner.engine, fitted, seed).map(|(gs, d, a, reward, done_prob)| {
                (
                    ResetInitData {
                        detections: detections_to_scored_boxes(&d, &class_names),
                        anticipated_detections: detections_to_scored_boxes(&a, &class_names),
                        reward,
                        done_prob,
                    },
                    Some(gs),
                )
            })
        } else {
            inner.engine.reset_temporal_cpu(fitted, seed).map_err(err).and_then(|t| {
                let reward = validate_finite_opt_f32(t.reward, "reward")?;
                let done_prob = validate_finite_opt_prob(t.done_prob, "done_prob")?;
                Ok((
                    ResetInitData {
                        detections: detections_to_scored_boxes(&t.detections, &class_names),
                        anticipated_detections: detections_to_scored_boxes(
                            &t.anticipated_detections,
                            &class_names,
                        ),
                        reward,
                        done_prob,
                    },
                    None,
                ))
            })
        };
        let (init_data, new_gpu_temporal) = match res {
            Ok(v) => v,
            Err(e) => {
                let _ = inner.engine.restore_rollout_state(&prev_rollout);
                return Err(e);
            }
        };

        inner.gpu_temporal = new_gpu_temporal;
        inner.temporal_initialized = true;
        inner.last_temporal_fit = None;
        inner.finish_state_transition(shadow);
        Ok(init_data)
    }

    /// Snapshot the current rollout state (and active shadow environment) in O(1).
    pub fn fork_snapshot(&self) -> Result<u32, String> {
        let mut inner = self.inner.borrow_mut();
        let snap = OmniSnapshot {
            rollout_state: inner.engine.fork_rollout_state(),
            shadow_env: inner.shadow_env.as_ref().map(|e| e.clone_box()),
            shadow_env_id: inner.shadow_env_id.clone(),
        };
        Ok(inner.snapshots.insert(snap))
    }

    /// Restore a previously forked snapshot handle without consuming it.
    pub fn restore_snapshot(&self, id: u32) -> Result<(), String> {
        let mut inner = self.inner.borrow_mut();
        let (state, shadow) = {
            let snap = inner.snapshots.get(id).ok_or_else(|| format!("unknown snapshot handle {id}"))?;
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
            let sh = snap
                .shadow_env
                .as_ref()
                .zip(snap.shadow_env_id.as_ref())
                .map(|(e, sid)| (e.clone_box(), sid.clone()));
            (snap.rollout_state.clone(), sh)
        };
        inner.engine.restore_rollout_state(&state).map_err(err)?;
        inner.finish_state_transition(shadow);
        Ok(())
    }

    /// Release a previously forked snapshot handle (no-op if unknown or already dropped).
    pub fn drop_snapshot(&self, id: u32) {
        self.inner.borrow_mut().snapshots.remove(id);
    }
}

fn build_reset_output(
    target_size: [u32; 2],
    rgba: Vec<u8>,
    init: ResetInitData,
    shadow_env: Option<String>,
    timing_ms: f64,
) -> OmniResetOutput {
    OmniResetOutput {
        width: target_size[0],
        height: target_size[1],
        rgba,
        detections: init.detections,
        anticipated_detections: init.anticipated_detections,
        reward: init.reward,
        done_prob: init.done_prob,
        shadow_env,
        timing_ms,
    }
}
