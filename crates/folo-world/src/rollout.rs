//! Stateful autoregressive rollout engine ([`RolloutEngine`]) with device-resident context ring,
//! O(1) counterfactual state branching ([`RolloutState`]), and [`folo_gpu::ForwardPlans::run_many`]
//! command-list replay for zero-upload GPU stepping.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::Image;
use folo_data::world::{Action, DoneFlag};
use folo_gpu::ForwardPlans;

use crate::codec::{images_to_context_tensor, neg_one_tensor_to_image};
use crate::config::WorldActionConfig;
use crate::error::{Result, WorldError};
use crate::model::{WorldModel, symexp_f32};
use crate::sampler::{SampleConfig, sample_next_frame_from_noise};

/// Snapshot of a [`RolloutEngine`]'s device-resident context buffer, step count, and Philox RNG stream.
///
/// Cloning a [`RolloutState`] is O(1) (shared immutable tensor storage + counters), making counterfactual
/// action branching instantaneous and deterministic.
#[derive(Debug, Clone)]
pub struct RolloutState {
    /// Device-resident context frames `[1, 3 * L, H, W]` in `[-1.0, 1.0]`.
    pub context: Tensor,
    /// Number of transitions stepped since the last reset.
    pub step: u64,
    /// Base Philox seed for sampling noise.
    pub seed: u64,
    /// Monotonic counter deriving each step's Philox noise stream.
    pub rng_counter: u64,
}

/// Output of one autoregressive [`RolloutEngine::step`].
#[derive(Debug, Clone)]
pub struct RolloutStep {
    /// Device-resident predicted frame `[1, 3, H, W]` in `[-1.0, 1.0]`.
    pub frame: Tensor,
    /// Optional device-resident symlog reward `[1, 1]`.
    pub reward_tensor: Option<Tensor>,
    /// Optional device-resident 2-class done logits `[1, 2]` (`[running, done]`).
    pub done_logits: Option<Tensor>,
    /// 1-based step index after applying the action.
    pub step: u64,
}

impl RolloutStep {
    /// Download and convert [`Self::frame`] into an RGB [`Image`].
    pub fn frame_image(&self) -> Result<Image> {
        neg_one_tensor_to_image(&self.frame)
    }

    /// Download and invert the symlog reward scalar, if predicted.
    pub fn reward(&self) -> Result<Option<f32>> {
        let Some(ref t) = self.reward_tensor else {
            return Ok(None);
        };
        let v = t.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
        let raw = v.first().copied().unwrap_or(0.0);
        Ok(Some(symexp_f32(raw)))
    }

    /// Download and decode the 2-class done logits into a [`DoneFlag`], if predicted.
    pub fn done(&self) -> Result<Option<DoneFlag>> {
        let Some(ref t) = self.done_logits else {
            return Ok(None);
        };
        let v = t.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
        if v.len() < 2 {
            return Err(WorldError::Invalid(format!("done_logits expected 2 values, got {}", v.len())));
        }
        Ok(Some(if v[1] > v[0] { DoneFlag::Terminated } else { DoneFlag::Running }))
    }
}

/// Interactive autoregressive rollout runtime over any [`WorldModel`].
///
/// On GPU, each [`RolloutEngine::step`] compiles the full multi-step ODE integration plus context shift
/// into a single [`ForwardPlans::run_many`] command list and replays it with zero host-to-device uploads
/// for discrete actions (pre-cached on device at construction time).
pub struct RolloutEngine<W: WorldModel> {
    model: W,
    sample_cfg: SampleConfig,
    state: RolloutState,
    plans: ForwardPlans,
    externals: Vec<Tensor>,
    discrete_actions: Vec<Tensor>,
    device: Device,
    dtype: DType,
}

impl<W: WorldModel> RolloutEngine<W> {
    /// Create a [`RolloutEngine`] in eval mode with a zero-initialised context buffer.
    ///
    /// Call [`Self::reset_frames`] or [`Self::reset_tensor`] before stepping.
    pub fn new(model: W, sample_cfg: SampleConfig, seed: u64) -> Result<Self> {
        sample_cfg.validate()?;
        model.eval();
        let device = model.device();
        let dtype = model.weight_dtype();
        let cfg = model.config();
        let [w, h] = cfg.image_size;
        let context = Tensor::zeros_with([1, cfg.context_channels(), h as usize, w as usize], dtype, device)?;
        let externals: Vec<Tensor> = model.named_tensors().into_iter().map(|nt| nt.tensor).collect();
        let discrete_actions = build_discrete_action_cache(&cfg.action, device)?;

        Ok(Self {
            model,
            sample_cfg,
            state: RolloutState { context, step: 0, seed, rng_counter: 0 },
            plans: ForwardPlans::new(),
            externals,
            discrete_actions,
            device,
            dtype,
        })
    }

    /// Borrow the underlying world model.
    pub fn model(&self) -> &W {
        &self.model
    }

    /// Active sampling configuration.
    pub fn sample_config(&self) -> &SampleConfig {
        &self.sample_cfg
    }

    /// Update the active sampling configuration.
    pub fn set_sample_config(&mut self, cfg: SampleConfig) -> Result<()> {
        cfg.validate()?;
        self.sample_cfg = cfg;
        Ok(())
    }

    /// Current rollout state (context tensor, step count, Philox RNG state).
    pub fn state(&self) -> &RolloutState {
        &self.state
    }

    /// Enable or disable [`ForwardPlans::run_many`] command-list caching (enabled by default).
    pub fn set_plans_enabled(&self, on: bool) {
        self.plans.set_enabled(on);
    }

    /// Number of GPU rollout steps answered from a cached [`ForwardPlans`] command list.
    pub fn plan_replays(&self) -> u64 {
        self.plans.replays()
    }

    /// Reason the last GPU plan recording was declined, if any.
    pub fn plan_refusal(&self) -> Option<String> {
        self.plans.refusal()
    }

    /// Reset the context window from RGB [`Image`]s (oldest to newest) and optionally reseed sampling noise.
    pub fn reset_frames(&mut self, frames: &[Image], seed: Option<u64>) -> Result<()> {
        let cfg = self.model.config();
        let ctx = images_to_context_tensor(frames, cfg.context_len, cfg.image_size, self.device, self.dtype)?;
        self.reset_tensor(ctx, seed)
    }

    /// Reset the context window directly from a `[1, 3 * L, H, W]` tensor in `[-1.0, 1.0]`.
    pub fn reset_tensor(&mut self, context: Tensor, seed: Option<u64>) -> Result<()> {
        let cfg = self.model.config();
        let (b, c, h, w) = context.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "RolloutEngine::reset_tensor: expected [1, {}, H, W], got {:?}",
                cfg.context_channels(),
                context.dims()
            ))
        })?;
        if b != 1 || c != cfg.context_channels() {
            return Err(WorldError::Invalid(format!(
                "RolloutEngine::reset_tensor: shape [{b}, {c}, {h}, {w}] does not match [1, {}, _, _]",
                cfg.context_channels()
            )));
        }
        let mut ctx = context.contiguous()?;
        if ctx.dtype() != self.dtype {
            ctx = ctx.to_dtype(self.dtype)?;
        }
        if ctx.device() != self.device {
            ctx = ctx.to_device(self.device)?;
        }
        self.state =
            RolloutState { context: ctx, step: 0, seed: seed.unwrap_or(self.state.seed), rng_counter: 0 };
        Ok(())
    }

    /// Snapshot the current state for O(1) counterfactual branching.
    pub fn fork_state(&self) -> RolloutState {
        self.state.clone()
    }

    /// Restore a previously snapshotted [`RolloutState`].
    pub fn restore_state(&mut self, state: RolloutState) -> Result<()> {
        let cfg = self.model.config();
        let (b, c, _, _) = state.context.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "RolloutEngine::restore_state: invalid context shape {:?}",
                state.context.dims()
            ))
        })?;
        if b != 1 || c != cfg.context_channels() {
            return Err(WorldError::Invalid(format!(
                "RolloutEngine::restore_state: context channels {c} != expected {}",
                cfg.context_channels()
            )));
        }
        if state.context.device() != self.device || state.context.dtype() != self.dtype {
            return Err(WorldError::Invalid(format!(
                "RolloutEngine::restore_state: state ({:?}, {}) does not match engine ({:?}, {})",
                state.context.device(),
                state.context.dtype(),
                self.device,
                self.dtype
            )));
        }
        self.state = state;
        Ok(())
    }

    /// Advance the rollout by one step using `action` and the engine's active [`SampleConfig`].
    pub fn step(&mut self, action: &Action) -> Result<RolloutStep> {
        let cfg = self.sample_cfg;
        self.step_with_config(action, &cfg)
    }

    /// Advance the rollout by one step using `action` and an explicit per-step [`SampleConfig`].
    pub fn step_with_config(&mut self, action: &Action, cfg: &SampleConfig) -> Result<RolloutStep> {
        cfg.validate()?;
        let _ng = no_grad();
        with_autocast(false, || -> Result<RolloutStep> {
            let (_, _, h, w) = self.state.context.dims4()?;
            let mut step_rng =
                Rng::seed(folo_data::mix_seed(&[self.state.seed, self.state.rng_counter, 0x574F_524C]));
            let z0 = Tensor::randn_on([1, 3, h, w], 0.0, 1.0, self.dtype, self.device, &mut step_rng)?;
            let action_tensor = self.prepare_action_tensor(action)?;

            let model_cfg = self.model.config();
            let context_len = model_cfg.context_len;
            let has_rd = model_cfg.predict_reward_done;
            let plan_key = [
                cfg.solver.plan_tag(),
                cfg.num_steps as u64,
                cfg.cfg_scale.to_bits() as u64,
                cfg.context_noise_level.to_bits() as u64,
                u64::from(cfg.clamp_output),
                context_len as u64,
                u64::from(has_rd),
            ];

            let externals = &self.externals;
            let list_ext = |f: &mut dyn FnMut(&Tensor)| {
                for t in externals {
                    f(t);
                }
            };

            let model = &self.model;
            let outs = self.plans.run_many::<WorldError>(
                &plan_key,
                &[&self.state.context, &z0, &action_tensor],
                &list_ext,
                |ins| {
                    let sampled = sample_next_frame_from_noise(model, ins[0], ins[2], ins[1], cfg)?;
                    let mut out = Vec::with_capacity(4);
                    out.push(sampled.frame.clone());
                    if context_len > 1 {
                        let tail = ins[0].narrow(1, 3, 3 * (context_len - 1))?;
                        let next_ctx = Tensor::cat(&[tail, sampled.frame], 1)?;
                        out.push(next_ctx);
                    }
                    if let Some(r) = sampled.reward {
                        out.push(r);
                    }
                    if let Some(d) = sampled.done_logits {
                        out.push(d);
                    }
                    Ok(out)
                },
            )?;

            let mut iter = outs.into_iter();
            let frame = iter.next().expect("frame output");
            let next_context =
                if context_len > 1 { iter.next().expect("shifted context output") } else { frame.clone() };
            let reward_tensor = if has_rd { iter.next() } else { None };
            let done_logits = if has_rd { iter.next() } else { None };

            self.state.context = next_context;
            self.state.step += 1;
            self.state.rng_counter += 1;

            Ok(RolloutStep { frame, reward_tensor, done_logits, step: self.state.step })
        })
    }

    /// Roll out a sequence of actions autoregressively, returning one [`RolloutStep`] per action.
    pub fn rollout(&mut self, actions: &[Action]) -> Result<Vec<RolloutStep>> {
        let mut out = Vec::with_capacity(actions.len());
        for a in actions {
            out.push(self.step(a)?);
        }
        Ok(out)
    }

    fn prepare_action_tensor(&self, action: &Action) -> Result<Tensor> {
        match (&self.model.config().action, action) {
            (WorldActionConfig::Discrete { num_actions }, Action::Discrete(idx)) => {
                let i = *idx as usize;
                if i >= *num_actions {
                    return Err(WorldError::Invalid(format!(
                        "discrete action {i} out of range 0..{num_actions}"
                    )));
                }
                Ok(self.discrete_actions[i].clone())
            }
            (WorldActionConfig::Continuous { dim }, Action::Continuous(vals)) => {
                if vals.len() != *dim {
                    return Err(WorldError::Invalid(format!(
                        "continuous action length {} != expected dim {dim}",
                        vals.len()
                    )));
                }
                if vals.iter().any(|v| !v.is_finite()) {
                    return Err(WorldError::Invalid("continuous action contains non-finite value".into()));
                }
                let mut t = Tensor::from_slice(vals, [1, *dim])?;
                if self.dtype != DType::F32 {
                    t = t.to_dtype(self.dtype)?;
                }
                if !self.device.is_cpu() {
                    t = t.to_device(self.device)?;
                }
                Ok(t)
            }
            (cfg, act) => {
                Err(WorldError::Invalid(format!("action {act:?} does not match model action config {cfg:?}")))
            }
        }
    }
}

fn build_discrete_action_cache(cfg: &WorldActionConfig, device: Device) -> Result<Vec<Tensor>> {
    match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let mut cache = Vec::with_capacity(num_actions);
            for i in 0..num_actions {
                cache.push(Tensor::full_with([1], i as f64, DType::U32, device)?);
            }
            Ok(cache)
        }
        WorldActionConfig::Continuous { .. } => Ok(Vec::new()),
    }
}
