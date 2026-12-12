//! DreamerV3 / TD-MPC2 object- and memory-aware Actor-Critic networks ([`OmniPolicyHead`],
//! [`OmniPolicyDist`], [`OmniCriticNet`], [`OmniCriticEnsemble`], [`OmniQCriticNet`],
//! [`OmniQCriticEnsemble`], [`OmniActorCritic`], [`simnorm`], [`expected_q_actor_loss`]).
//!
//! All forward passes, distribution log-probs/entropies, distributional decoding, Expected-Q
//! soft policy gradients, and sub-ms reflex action selection compile cleanly to
//! `wasm32-unknown-unknown`.

mod nets;
mod offline;

pub use nets::{
    MlpLayer, OmniCriticEnsemble, OmniCriticNet, OmniPolicyHead, OmniQCriticEnsemble, OmniQCriticNet, simnorm,
};

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::{Action, ActionSpace};
use folo_nn::Module;
use folo_world::{SymlogTwoHot, WorldActionConfig, symexp, symlog};

use crate::engine::{BatchedOmniState, OmniRolloutState};
use crate::error::{OmniError, Result};
use crate::model::ops::match_dtype;
use crate::model::{FoloOmniModel, FuturePyramid, OmniPerceptionContext};

use super::config::{OmniActorCriticConfig, OmniCriticAgg};
pub use super::dist::OmniPolicyDist;
use super::dist::validate_action_space_bounds;
use super::features::{
    OmniRlFeatures, extract_rl_features_from_batched_state_mode, extract_rl_features_from_ctx_mode,
    extract_rl_features_from_future_mode, extract_rl_features_from_state_mode,
};
use super::returns::ReturnNormalizer;

/// Minimum RMS floor when whitening Q-advantages so small noisy early Q-values never amplify into
/// premature policy collapse.
const EXPECTED_Q_ADV_RMS_FLOOR: f32 = 0.1;

/// Unified DreamerV3 / TD-MPC2 Object- & Memory-Aware Actor-Critic for [`FoloOmniModel`].
///
/// Bundles:
/// - [`OmniPolicyHead`] (`actor`): LayerNorm + SiLU (+ optional SimNorm) discrete unimix or
///   continuous tanh-Gaussian policy,
/// - [`OmniCriticEnsemble`] (`critics` / `target_critics`): state-value `V(s)` distributional
///   critics when `config.use_q_critic == false`,
/// - [`OmniQCriticEnsemble`] (`q_critics` / `target_q_critics`): discrete action-value `Q(s, a)`
///   distributional critics when `config.use_q_critic == true`,
/// - [`ReturnNormalizer`] (`return_normalizer`): DreamerV3 5th/95th percentile return normalizer.
pub struct OmniActorCritic {
    config: OmniActorCriticConfig,
    /// Trainable Actor policy head.
    pub actor: OmniPolicyHead,
    /// Trainable state-value distributional Critic ensemble (active when `use_q_critic == false`).
    pub critics: OmniCriticEnsemble,
    /// Slow-EMA target state-value Critic ensemble (`requires_grad = false`).
    pub target_critics: OmniCriticEnsemble,
    /// Optional trainable discrete action-value distributional `Q(s, a)` Critic ensemble
    /// (`Some` when `config.use_q_critic == true`).
    pub q_critics: Option<OmniQCriticEnsemble>,
    /// Optional slow-EMA target discrete action-value `Q(s, a)` Critic ensemble
    /// (`Some` and `requires_grad = false` when `config.use_q_critic == true`).
    pub target_q_critics: Option<OmniQCriticEnsemble>,
    /// DreamerV3 5th/95th percentile return normalizer state.
    pub return_normalizer: ReturnNormalizer,
    /// Cached device-resident `[1, num_bins]` `F32` bin centers (excluded from `.folo` weights).
    bins_f32: Tensor,
    /// Cached device-resident `[1, num_bins]` `F32` bin indices `0..num_bins` (excluded from `.folo`).
    idx_grid_f32: Tensor,
}

impl OmniActorCritic {
    /// Construct a fresh [`OmniActorCritic`] with small-gain Actor output init, zero-init Critic
    /// output projections (`V_k(s) == 0.0` or `Q_k(s, a) == 0.0`), and target critics initialized
    /// identically to live critics.
    pub fn new(config: OmniActorCriticConfig, rng: &mut Rng) -> Result<Self> {
        config.validate()?;
        let actor = OmniPolicyHead::new(&config, rng)?;
        let (critics, target_critics, q_critics, target_q_critics) = if config.use_q_critic {
            let qc = OmniQCriticEnsemble::new(&config, rng)?;
            let tqc = OmniQCriticEnsemble::new(&config, &mut Rng::seed(0))?;
            {
                let _ng = no_grad();
                for (dst, src) in tqc.named_tensors().iter().zip(qc.named_tensors()) {
                    dst.tensor.copy_from(&src.tensor)?;
                    dst.tensor.set_requires_grad(false);
                }
            }
            tqc.eval();
            (OmniCriticEnsemble::empty(), OmniCriticEnsemble::empty(), Some(qc), Some(tqc))
        } else {
            let c = OmniCriticEnsemble::new(&config, rng)?;
            let tc = OmniCriticEnsemble::new(&config, &mut Rng::seed(0))?;
            {
                let _ng = no_grad();
                for (dst, src) in tc.named_tensors().iter().zip(c.named_tensors()) {
                    dst.tensor.copy_from(&src.tensor)?;
                    dst.tensor.set_requires_grad(false);
                }
            }
            tc.eval();
            (c, tc, None, None)
        };

        let bins_f32 = build_bin_centers_tensor(config.twohot, Device::Cpu)?;
        let idx_grid_f32 = build_bin_index_tensor(config.twohot, Device::Cpu)?;
        Ok(Self {
            config,
            actor,
            critics,
            target_critics,
            q_critics,
            target_q_critics,
            return_normalizer: ReturnNormalizer::default(),
            bins_f32,
            idx_grid_f32,
        })
    }

    /// Model architecture and distribution configuration.
    pub fn config(&self) -> &OmniActorCriticConfig {
        &self.config
    }

    /// Distributional [`SymlogTwoHot`] codec shared by all critics.
    pub fn twohot(&self) -> SymlogTwoHot {
        self.config.twohot
    }

    /// Device on which this Actor-Critic resides.
    pub fn device(&self) -> Device {
        self.actor.device()
    }

    /// Floating weight dtype of this Actor-Critic (`F32` or `F16`).
    pub fn weight_dtype(&self) -> DType {
        self.actor.weight_dtype()
    }

    /// Cached device-resident `[1, num_bins]` `F32` symlog two-hot bin centers (for GPU plan externals).
    #[inline]
    pub(crate) fn bins_f32(&self) -> &Tensor {
        &self.bins_f32
    }

    /// Borrow the active live critic ensemble as `&dyn Module` (`q_critics` when `use_q_critic`,
    /// otherwise `critics`).
    pub fn active_critics_module(&self) -> &dyn Module {
        match &self.q_critics {
            Some(qc) => qc,
            None => &self.critics,
        }
    }

    /// Borrow the active slow-EMA target critic ensemble as `&dyn Module`.
    pub fn active_target_critics_module(&self) -> &dyn Module {
        match &self.target_q_critics {
            Some(tqc) => tqc,
            None => &self.target_critics,
        }
    }

    /// Trainable parameters of the active live critic ensemble (`q_critics` or `critics`).
    pub fn critic_parameters(&self) -> Vec<Tensor> {
        self.active_critics_module().parameters()
    }

    /// Mark target critic parameters non-differentiable and eval mode (called after weight load).
    pub(crate) fn freeze_target_critics(&self) {
        self.target_critics.eval();
        for nt in self.target_critics.named_tensors() {
            nt.tensor.set_requires_grad(false);
        }
        if let Some(ref tqc) = self.target_q_critics {
            tqc.eval();
            for nt in tqc.named_tensors() {
                nt.tensor.set_requires_grad(false);
            }
        }
    }

    /// Deep-copy structure, weights (actor, live critics, target critics), and `return_normalizer`
    /// onto the same device and dtype.
    pub fn clone_weights(&self) -> Result<Self> {
        let mut copy = Self::new(self.config.clone(), &mut Rng::seed(0))?;
        let dt = self.weight_dtype();
        let dev = self.device();
        if dt != DType::F32 {
            copy.to_dtype(dt)?;
        }
        if !dev.is_cpu() {
            copy.to_device(dev)?;
        }
        {
            let _ng = no_grad();
            for (dst, src) in copy.named_tensors().iter().zip(self.named_tensors()) {
                dst.tensor.copy_from(&src.tensor)?;
            }
        }
        copy.return_normalizer = self.return_normalizer.clone();
        copy.freeze_target_critics();
        if !self.is_training() {
            copy.eval();
        }
        Ok(copy)
    }

    /// Extract `[B, feature_dim]` features from `ctx` using `self.config.feature_mode`.
    pub fn extract_features_from_ctx(
        &self,
        ctx: &OmniPerceptionContext,
        memory: Option<&Tensor>,
    ) -> Result<OmniRlFeatures> {
        extract_rl_features_from_ctx_mode(ctx, memory, self.config.feature_mode)
    }

    /// Extract `[1, feature_dim]` features from a single-stream [`OmniRolloutState`] using
    /// `self.config.feature_mode`.
    pub fn extract_features_from_state(
        &self,
        omni: &FoloOmniModel,
        state: &OmniRolloutState,
    ) -> Result<OmniRlFeatures> {
        extract_rl_features_from_state_mode(omni, state, self.config.feature_mode)
    }

    /// Extract `[active_branches, feature_dim]` features from a [`BatchedOmniState`] using
    /// `self.config.feature_mode`.
    pub fn extract_features_from_batched_state(
        &self,
        omni: &FoloOmniModel,
        state: &BatchedOmniState,
        active_branches: Option<usize>,
    ) -> Result<OmniRlFeatures> {
        extract_rl_features_from_batched_state_mode(omni, state, active_branches, self.config.feature_mode)
    }

    /// Extract `[B, feature_dim]` zero-re-encode features from a [`FuturePyramid`] using
    /// `self.config.feature_mode`.
    pub fn extract_features_from_future(
        &self,
        omni: &FoloOmniModel,
        future: &FuturePyramid,
        prev_n3: Option<&Tensor>,
        memory: Option<&Tensor>,
    ) -> Result<OmniRlFeatures> {
        extract_rl_features_from_future_mode(omni, future, prev_n3, memory, self.config.feature_mode)
    }

    /// Evaluate the live Actor on `[B, feature_dim]` state features.
    pub fn forward_actor(&self, features: &Tensor) -> Result<OmniPolicyDist> {
        self.actor.forward_dist(features)
    }

    /// Evaluate all live state-value distributional critics on `[B, feature_dim]`, returning
    /// `num_critics` raw `[B, num_bins]` logit tensors (requires `use_q_critic == false`).
    pub fn forward_critic_logits(&self, features: &Tensor) -> Result<Vec<Tensor>> {
        self.critics.forward_logits(features, self.config.feature_dim)
    }

    /// Evaluate all slow-EMA target state-value critics on `[B, feature_dim]` under `no_grad`
    /// (requires `use_q_critic == false`).
    pub fn forward_target_critic_logits(&self, features: &Tensor) -> Result<Vec<Tensor>> {
        let _ng = no_grad();
        self.target_critics.forward_logits(features, self.config.feature_dim)
    }

    /// Evaluate all live action-value `Q(s, a)` critics on `[B, feature_dim]`, returning
    /// `num_critics` `[B, num_actions, num_bins]` logit tensors (requires `use_q_critic == true`).
    pub fn forward_q_critic_logits(&self, features: &Tensor) -> Result<Vec<Tensor>> {
        let qc = self.q_critics.as_ref().ok_or_else(|| {
            OmniError::Invalid("OmniActorCritic::forward_q_critic_logits requires use_q_critic = true".into())
        })?;
        qc.forward_q_logits(features, self.config.feature_dim)
    }

    /// Evaluate all slow-EMA target `Q(s, a)` critics on `[B, feature_dim]` under `no_grad`,
    /// returning `num_critics` `[B, num_actions, num_bins]` logit tensors (requires `use_q_critic == true`).
    pub fn forward_target_q_critic_logits(&self, features: &Tensor) -> Result<Vec<Tensor>> {
        let _ng = no_grad();
        let tqc = self.target_q_critics.as_ref().ok_or_else(|| {
            OmniError::Invalid(
                "OmniActorCritic::forward_target_q_critic_logits requires use_q_critic = true".into(),
            )
        })?;
        tqc.forward_q_logits(features, self.config.feature_dim)
    }

    /// Decode a single critic's `[B, num_bins]` logits into scalar values `[B]` in strict `F32`
    /// using cached device-resident bin centers (zero host-to-device uploads).
    pub fn decode_critic_logits(&self, logits: &Tensor) -> Result<Tensor> {
        let bins = if self.bins_f32.device() == logits.device() {
            self.bins_f32.clone()
        } else {
            self.bins_f32.to_device(logits.device())?
        };
        decode_twohot_with_bins(self.config.twohot, logits, &bins)
    }

    /// Decode a single Q-critic's `[B, num_actions, num_bins]` logits into scalar Q-values
    /// `[B, num_actions]` in strict `F32` using cached device-resident bin centers.
    pub fn decode_q_critic_logits(&self, q_logits: &Tensor) -> Result<Tensor> {
        let (b, a, k) = q_logits.dims3().map_err(|_| {
            OmniError::Invalid(format!(
                "OmniActorCritic::decode_q_critic_logits: expected [B, A, {}], got {:?}",
                self.config.twohot.num_bins,
                q_logits.dims()
            ))
        })?;
        let flat = q_logits.reshape([b * a, k])?;
        let decoded = self.decode_critic_logits(&flat)?;
        Ok(decoded.reshape([b, a])?)
    }

    /// Gather the `[B, num_bins]` symlog two-hot Q-logits for taken discrete actions (`[B]` or
    /// `[B, 1]` `U32`/`I64`) from a `[B, num_actions, num_bins]` Q-logit tensor with zero readbacks.
    pub fn gather_action_q_logits(&self, q_logits: &Tensor, action_indices: &Tensor) -> Result<Tensor> {
        let (b, a, k) = q_logits.dims3().map_err(|_| {
            OmniError::Invalid(format!(
                "OmniActorCritic::gather_action_q_logits: expected [B, A, K], got {:?}",
                q_logits.dims()
            ))
        })?;
        if b == 0 || a == 0 || k != self.config.twohot.num_bins {
            return Err(OmniError::Invalid(format!(
                "OmniActorCritic::gather_action_q_logits: invalid shape [{b}, {a}, {k}]"
            )));
        }
        let idx_3d = match action_indices.dims() {
            [n] | [n, 1] if *n == b => {
                action_indices.reshape([b, 1, 1])?.broadcast_to([b, 1, k])?.contiguous()?
            }
            dims => {
                return Err(OmniError::Invalid(format!(
                    "OmniActorCritic::gather_action_q_logits: expected action_indices [{b}] or [{b}, 1], got {dims:?}"
                )));
            }
        };
        with_autocast(false, || -> Result<Tensor> {
            let q_f32 = match_dtype(q_logits, DType::F32)?;
            Ok(q_f32.gather(1, &idx_3d)?.reshape([b, k])?)
        })
    }

    /// Aggregate per-critic value tensors (`Vec<[B]>` or `Vec<[B, A]>`) via [`OmniCriticAgg::Min`]
    /// or [`OmniCriticAgg::Mean`].
    pub fn aggregate_values(&self, values: &[Tensor]) -> Result<Tensor> {
        if values.is_empty() {
            return Err(OmniError::Invalid("OmniActorCritic::aggregate_values: empty value list".into()));
        }
        with_autocast(false, || -> Result<Tensor> {
            match self.config.critic_agg {
                OmniCriticAgg::Min => {
                    let mut acc = values[0].clone();
                    for v in &values[1..] {
                        acc = acc.minimum(v)?;
                    }
                    Ok(acc)
                }
                OmniCriticAgg::Mean => {
                    let mut acc = values[0].clone();
                    for v in &values[1..] {
                        acc = acc.add(v)?;
                    }
                    Ok(acc.div_scalar(values.len() as f32)?)
                }
            }
        })
    }

    /// Predict live ensemble aggregated discrete action values `Q_agg(s, a)` (`[B, A]` in `F32`,
    /// requires `use_q_critic == true`).
    pub fn predict_q_values(&self, features: &Tensor) -> Result<Tensor> {
        let logits_list = self.forward_q_critic_logits(features)?;
        let mut qs = Vec::with_capacity(logits_list.len());
        for logits in &logits_list {
            qs.push(self.decode_q_critic_logits(logits)?);
        }
        self.aggregate_values(&qs)
    }

    /// Predict slow-EMA target ensemble aggregated discrete action values `Q_target(s, a)`
    /// (`[B, A]` in `F32`, under `no_grad`, requires `use_q_critic == true`).
    pub fn predict_target_q_values(&self, features: &Tensor) -> Result<Tensor> {
        let _ng = no_grad();
        let logits_list = self.forward_target_q_critic_logits(features)?;
        let mut qs = Vec::with_capacity(logits_list.len());
        for logits in &logits_list {
            qs.push(self.decode_q_critic_logits(logits)?);
        }
        self.aggregate_values(&qs)
    }

    /// Predict live per-critic state value estimates `Vec<[B]>` in `F32` (for epistemic ensemble
    /// disagreement curiosity `std_k(V_k(s))`): returns `V_k(s)` for V-critics or
    /// `sum_a pi(a|s).detach() * Q_k(s, a)` for Q-critics.
    pub fn predict_critic_values_per_member(&self, features: &Tensor) -> Result<Vec<Tensor>> {
        if self.config.use_q_critic {
            let probs = with_autocast(false, || self.forward_actor(features)?.discrete_probs())?.detach();
            let logits_list = self.forward_q_critic_logits(features)?;
            let mut vals = Vec::with_capacity(logits_list.len());
            for logits in &logits_list {
                let qk = self.decode_q_critic_logits(logits)?;
                let v = with_autocast(false, || -> Result<Tensor> { Ok(probs.mul(&qk)?.sum(1, false)?) })?;
                vals.push(v);
            }
            Ok(vals)
        } else {
            let logits_list = self.forward_critic_logits(features)?;
            let mut vals = Vec::with_capacity(logits_list.len());
            for logits in &logits_list {
                vals.push(self.decode_critic_logits(logits)?);
            }
            Ok(vals)
        }
    }

    /// Predict live ensemble aggregated state values `[B]` in `F32`:
    /// - When `use_q_critic == false`: `agg_k(V_k(s))`.
    /// - When `use_q_critic == true`: exact policy expectation `V(s) = sum_a pi(a|s) * Q_agg(s, a)`.
    pub fn predict_value(&self, features: &Tensor) -> Result<Tensor> {
        if self.config.use_q_critic {
            let q_agg = self.predict_q_values(features)?;
            let probs = with_autocast(false, || self.forward_actor(features)?.discrete_probs())?;
            with_autocast(false, || Ok(probs.mul(&q_agg)?.sum(1, false)?))
        } else {
            let logits_list = self.forward_critic_logits(features)?;
            let mut vals = Vec::with_capacity(logits_list.len());
            for logits in &logits_list {
                vals.push(self.decode_critic_logits(logits)?);
            }
            self.aggregate_values(&vals)
        }
    }

    /// Predict slow-EMA target ensemble aggregated state values `[B]` in `F32` under `no_grad`:
    /// - When `use_q_critic == false`: `agg_k(V_target_k(s))`.
    /// - When `use_q_critic == true`: `V_target(s) = sum_a pi(a|s) * Q_target_agg(s, a)`.
    pub fn predict_target_value(&self, features: &Tensor) -> Result<Tensor> {
        let _ng = no_grad();
        if self.config.use_q_critic {
            let q_agg = self.predict_target_q_values(features)?;
            let probs = with_autocast(false, || self.forward_actor(features)?.discrete_probs())?;
            with_autocast(false, || Ok(probs.mul(&q_agg)?.sum(1, false)?))
        } else {
            let logits_list = self.forward_target_critic_logits(features)?;
            let mut vals = Vec::with_capacity(logits_list.len());
            for logits in &logits_list {
                vals.push(self.decode_critic_logits(logits)?);
            }
            self.aggregate_values(&vals)
        }
    }

    /// Compute two-hot cross-entropy loss in strict `F32` (AMP-safe) from `[B, num_bins]` logits
    /// and `[B]` scalar targets, with optional per-sample survival weights `[B]` (zero host uploads).
    pub fn twohot_loss_from_logits(
        &self,
        logits: &Tensor,
        targets: &Tensor,
        weights: Option<&Tensor>,
    ) -> Result<Tensor> {
        let idx_grid = if self.idx_grid_f32.device() == logits.device() {
            self.idx_grid_f32.clone()
        } else {
            self.idx_grid_f32.to_device(logits.device())?
        };
        twohot_loss_with_indices(self.config.twohot, logits, targets, &idx_grid, weights)
    }

    /// Update slow-EMA target critics in place: `target <- (1 - tau) * target + tau * live`.
    pub fn ema_update_targets(&self, tau: f32) -> Result<()> {
        if !tau.is_finite() || !(0.0..=1.0).contains(&tau) {
            return Err(OmniError::Invalid(format!(
                "OmniActorCritic::ema_update_targets: tau must be finite and in [0.0, 1.0], got {tau}"
            )));
        }
        if tau == 0.0 {
            return Ok(());
        }
        let _ng = no_grad();
        with_autocast(false, || -> Result<()> {
            let keep = 1.0 - tau;
            let dst_tensors = self.active_target_critics_module().named_tensors();
            let src_tensors = self.active_critics_module().named_tensors();
            for (dst, src) in dst_tensors.iter().zip(src_tensors.iter()) {
                let updated = if tau == 1.0 {
                    src.tensor.clone()
                } else {
                    dst.tensor.mul_scalar(keep)?.add(&src.tensor.mul_scalar(tau)?)?
                };
                dst.tensor.copy_from(&updated)?;
            }
            Ok(())
        })
    }

    /// Fast sub-millisecond reflex action selection directly from a single-stream
    /// [`OmniRolloutState`] (using `self.config.feature_mode` and `FoloOmniModel`'s shared
    /// perception pyramid + cached `prev_n3`).
    pub fn select_action(
        &self,
        omni: &FoloOmniModel,
        state: &OmniRolloutState,
        action_space: &ActionSpace,
        greedy: bool,
        rng: &mut Rng,
    ) -> Result<Action> {
        validate_action_space_compat(&self.config.action, action_space, "OmniActorCritic::select_action")?;
        let _ng = no_grad();
        let feats = self.extract_features_from_state(omni, state)?;
        let dist = self.forward_actor(feats.as_tensor())?;
        let mut actions =
            if greedy { dist.greedy_actions(action_space)? } else { dist.sample_actions(action_space, rng)? };
        actions.pop().ok_or_else(|| OmniError::Invalid("OmniActorCritic::select_action: empty batch".into()))
    }

    /// Batched action selection over `active_branches` (`<= state.batch_size`) of a
    /// [`BatchedOmniState`] using `self.config.feature_mode`.
    pub fn select_actions_batched(
        &self,
        omni: &FoloOmniModel,
        state: &BatchedOmniState,
        active_branches: usize,
        action_space: &ActionSpace,
        greedy: bool,
        rng: &mut Rng,
    ) -> Result<Vec<Action>> {
        validate_action_space_compat(
            &self.config.action,
            action_space,
            "OmniActorCritic::select_actions_batched",
        )?;
        let _ng = no_grad();
        let feats = self.extract_features_from_batched_state(omni, state, Some(active_branches))?;
        let dist = self.forward_actor(feats.as_tensor())?;
        if greedy { dist.greedy_actions(action_space) } else { dist.sample_actions(action_space, rng) }
    }
}

impl Module for OmniActorCritic {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("actor", &self.actor);
        if let (Some(qc), Some(tqc)) = (&self.q_critics, &self.target_q_critics) {
            f("q_critics", qc);
            f("target_q_critics", tqc);
        } else {
            f("critics", &self.critics);
            f("target_critics", &self.target_critics);
        }
    }

    fn to_device(&mut self, device: Device) -> folo_nn::Result<()> {
        for nt in self.named_tensors() {
            nt.tensor.to_device_(device)?;
        }
        self.bins_f32.to_device_(device)?;
        self.idx_grid_f32.to_device_(device)?;
        Ok(())
    }
}

/// Zero-Variance Exact Discrete Expected-Q Soft Policy Gradient loss (with optional PPO clipped
/// trust region and survival weights) in strict `F32`.
///
/// Computes:
/// - `pi_base = pi_old.unwrap_or(pi.detach())`
/// - `A_Q(s, a) = (Q(s, a).detach() - sum_{a'} pi_base(a'|s) * Q(s, a').detach()) / return_scale`
///   (optionally divided by on-device RMS `max(sqrt(mean(A_Q^2)), 0.1)` when `whiten_adv = true`),
/// - When `ppo_clip_eps == 0.0` (or `pi_old` is `None`):
///   `L_actor = E_s [ w_s * sum_a pi(a|s) * (entropy_coef * log pi(a|s) - A_Q(s, a)) ]`,
/// - When `ppo_clip_eps > 0.0` and `pi_old` is `Some`:
///   symmetric Total-Variation trust-region clipping (`|pi(a|s) - pi_old(a|s)| <= ppo_clip_eps`)
///   so rare actions can recover without multiplicative `1 / pi_old` strangulation while bounding
///   every multi-epoch probability step:
///   `pi_clip = pi_old + clamp(pi - pi_old, -eps, +eps)`,
///   `obj_q(s) = sum_a min(pi * A_Q, pi_clip * A_Q)`,
///   `L_actor = E_s [ w_s * (-obj_q(s) - entropy_coef * H(pi(.|s))) ]`.
///
/// Returns `(actor_loss_scalar, mean_entropy_scalar)`.
#[allow(clippy::too_many_arguments)]
pub fn expected_q_actor_loss(
    dist: &OmniPolicyDist,
    q_values: &Tensor,
    pi_old: Option<&Tensor>,
    return_scale: f32,
    entropy_coef: f32,
    ppo_clip_eps: f32,
    whiten_adv: bool,
    weights: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    if !return_scale.is_finite() || return_scale <= 0.0 {
        return Err(OmniError::Invalid(format!(
            "expected_q_actor_loss: return_scale must be finite and > 0.0, got {return_scale}"
        )));
    }
    if !entropy_coef.is_finite() || entropy_coef < 0.0 {
        return Err(OmniError::Invalid(format!(
            "expected_q_actor_loss: entropy_coef must be finite and >= 0.0, got {entropy_coef}"
        )));
    }
    if !ppo_clip_eps.is_finite() || !(0.0..1.0).contains(&ppo_clip_eps) {
        return Err(OmniError::Invalid(format!(
            "expected_q_actor_loss: ppo_clip_eps must be finite and in [0.0, 1.0), got {ppo_clip_eps}"
        )));
    }
    let OmniPolicyDist::Discrete { logits, .. } = dist else {
        return Err(OmniError::Invalid("expected_q_actor_loss: requires OmniPolicyDist::Discrete".into()));
    };
    let (b, a) = logits.dims2()?;
    if q_values.dims() != [b, a] || q_values.device() != logits.device() {
        return Err(OmniError::Invalid(format!(
            "expected_q_actor_loss: q_values ({:?}, {:?}) incompatible with logits ([{b}, {a}], {:?})",
            q_values.dims(),
            q_values.device(),
            logits.device()
        )));
    }
    if let Some(po) = pi_old
        && (po.dims() != [b, a] || po.device() != logits.device())
    {
        return Err(OmniError::Invalid(format!(
            "expected_q_actor_loss: pi_old ({:?}, {:?}) incompatible with logits ([{b}, {a}], {:?})",
            po.dims(),
            po.device(),
            logits.device()
        )));
    }
    if let Some(w) = weights
        && (w.dims() != [b] || w.device() != logits.device())
    {
        return Err(OmniError::Invalid(format!(
            "expected_q_actor_loss: weights ({:?}, {:?}) incompatible with batch ([{b}], {:?})",
            w.dims(),
            w.device(),
            logits.device()
        )));
    }

    with_autocast(false, || -> Result<(Tensor, Tensor)> {
        let probs = dist.discrete_probs()?;
        let entropy = dist.entropy()?;
        let q_det = match_dtype(&q_values.detach(), DType::F32)?;
        let pi_base = match pi_old {
            Some(po) => match_dtype(&po.detach(), DType::F32)?,
            None => probs.detach(),
        };
        let v_base = pi_base.mul(&q_det)?.sum(1, true)?;
        let mut adv_q = q_det.sub(&v_base)?.div_scalar(return_scale)?;
        if whiten_adv {
            let rms = adv_q.square()?.mean_all()?.sqrt()?.maximum_scalar(EXPECTED_Q_ADV_RMS_FLOOR)?;
            adv_q = adv_q.div(&rms)?;
        }
        let adv_q = adv_q.detach();

        let expected_adv = if ppo_clip_eps > 0.0
            && let Some(po) = pi_old
        {
            let po_det = match_dtype(&po.detach(), DType::F32)?;
            let clipped_probs = po_det.add(&probs.sub(&po_det)?.clamp(-ppo_clip_eps, ppo_clip_eps)?)?;
            let surr1 = probs.mul(&adv_q)?;
            let surr2 = clipped_probs.mul(&adv_q)?;
            surr1.minimum(&surr2)?.sum(1, false)?
        } else {
            probs.mul(&adv_q)?.sum(1, false)?
        };

        let per_state = if entropy_coef > 0.0 {
            expected_adv.neg()?.sub(&entropy.mul_scalar(entropy_coef)?)?
        } else {
            expected_adv.neg()?
        };

        let loss = if let Some(w) = weights {
            let w_f32 = match_dtype(&w.detach(), DType::F32)?;
            per_state.mul(&w_f32)?.mean_all()?
        } else {
            per_state.mean_all()?
        };
        let mean_ent = entropy.detach().mean_all()?;
        Ok((loss, mean_ent))
    })
}

pub(crate) fn validate_action_space_compat(
    cfg_action: &WorldActionConfig,
    space: &ActionSpace,
    caller: &str,
) -> Result<()> {
    validate_action_space_bounds(space, caller)?;
    match (cfg_action, space) {
        (WorldActionConfig::Discrete { num_actions }, ActionSpace::Discrete { names })
            if *num_actions == names.len() =>
        {
            Ok(())
        }
        (WorldActionConfig::Continuous { dim }, ActionSpace::Continuous { dim: sdim, .. }) if dim == sdim => {
            Ok(())
        }
        _ => Err(OmniError::Invalid(format!(
            "{caller}: ActionSpace {space:?} does not match actor config {cfg_action:?}"
        ))),
    }
}

pub(super) fn validate_feature_input(
    features: &Tensor,
    expected_dim: usize,
    device: Device,
    op: &str,
) -> Result<()> {
    let (b, d) = features.dims2().map_err(|_| {
        OmniError::Invalid(format!("{op}: expected features [B, {expected_dim}], got {:?}", features.dims()))
    })?;
    if b == 0 {
        return Err(OmniError::Invalid(format!("{op}: batch size must be >= 1")));
    }
    if d != expected_dim {
        return Err(OmniError::Invalid(format!(
            "{op}: feature dim ({d}) != configured feature_dim ({expected_dim})"
        )));
    }
    if !features.dtype().is_float() {
        return Err(OmniError::Invalid(format!(
            "{op}: features must be floating-point, got {}",
            features.dtype()
        )));
    }
    if features.device() != device {
        return Err(OmniError::Invalid(format!(
            "{op}: features device {:?} != model device {device:?}",
            features.device()
        )));
    }
    Ok(())
}

fn build_bin_centers_tensor(twohot: SymlogTwoHot, device: Device) -> Result<Tensor> {
    twohot.validate()?;
    let mut t = Tensor::from_vec(twohot.bin_centers(), [1, twohot.num_bins])?;
    if !device.is_cpu() {
        t = t.to_device(device)?;
    }
    Ok(t)
}

fn build_bin_index_tensor(twohot: SymlogTwoHot, device: Device) -> Result<Tensor> {
    twohot.validate()?;
    let indices: Vec<f32> = (0..twohot.num_bins).map(|i| i as f32).collect();
    let mut t = Tensor::from_vec(indices, [1, twohot.num_bins])?;
    if !device.is_cpu() {
        t = t.to_device(device)?;
    }
    Ok(t)
}

fn decode_twohot_with_bins(twohot: SymlogTwoHot, logits: &Tensor, bins_f32: &Tensor) -> Result<Tensor> {
    twohot.validate()?;
    let (b, k) = logits.dims2().map_err(|_| {
        OmniError::Invalid(format!(
            "decode_twohot_with_bins: expected logits [B, {}], got {:?}",
            twohot.num_bins,
            logits.dims()
        ))
    })?;
    if b == 0 || k != twohot.num_bins {
        return Err(OmniError::Invalid(format!(
            "decode_twohot_with_bins: invalid logits shape [{b}, {k}] (expected [B>=1, {}])",
            twohot.num_bins
        )));
    }
    with_autocast(false, || -> Result<Tensor> {
        let logits_f32 = match_dtype(logits, DType::F32)?;
        let probs = logits_f32.softmax(1)?;
        let raw = probs.mul(bins_f32)?.sum(1, false)?;
        let clamped = raw.clamp(-twohot.max_symlog, twohot.max_symlog)?;
        let symlog_val = raw.eq(&raw)?.where_cond(&clamped, &raw)?;
        Ok(symexp(&symlog_val)?)
    })
}

fn twohot_loss_with_indices(
    twohot: SymlogTwoHot,
    logits: &Tensor,
    targets: &Tensor,
    idx_grid: &Tensor,
    weights: Option<&Tensor>,
) -> Result<Tensor> {
    twohot.validate()?;
    let (b, k) = logits.dims2().map_err(|_| {
        OmniError::Invalid(format!(
            "twohot_loss_with_indices: expected logits [B, {}], got {:?}",
            twohot.num_bins,
            logits.dims()
        ))
    })?;
    if b == 0 || k != twohot.num_bins {
        return Err(OmniError::Invalid(format!(
            "twohot_loss_with_indices: invalid logits shape [{b}, {k}] (expected [B>=1, {}])",
            twohot.num_bins
        )));
    }
    let target_b = match targets.dims() {
        [tb] | [tb, 1] => *tb,
        dims => {
            return Err(OmniError::Invalid(format!(
                "twohot_loss_with_indices: expected targets [{b}] or [{b}, 1], got {dims:?}"
            )));
        }
    };
    if target_b != b || targets.device() != logits.device() {
        return Err(OmniError::Invalid(format!(
            "twohot_loss_with_indices: targets ({:?}, {:?}) incompatible with logits ([{b}, {k}], {:?})",
            targets.dims(),
            targets.device(),
            logits.device()
        )));
    }

    let half_k = ((k - 1) / 2) as f32;
    with_autocast(false, || -> Result<Tensor> {
        let logits_f32 = match_dtype(logits, DType::F32)?;
        let t_f32 = match_dtype(&targets.detach(), DType::F32)?.reshape([b])?;
        let y_sym = symlog(&t_f32)?.clamp(-twohot.max_symlog, twohot.max_symlog)?;
        let pos = y_sym
            .div_scalar(twohot.max_symlog)?
            .mul_scalar(half_k)?
            .add_scalar(half_k)?
            .clamp(0.0, (k - 1) as f32)?
            .reshape([b, 1])?;
        let raw_weights = pos.sub(idx_grid)?.abs()?.rsub_scalar(1.0)?.clamp(0.0, 1.0)?;
        let t_col = t_f32.reshape([b, 1])?;
        let twohot_w = t_col.eq(&t_col)?.where_cond(&raw_weights, &t_col)?;

        let log_probs = logits_f32.log_softmax(1)?;
        let zero = Tensor::zeros_with(log_probs.shape().clone(), DType::F32, log_probs.device())?;
        let safe_lp = twohot_w.eq_scalar(0.0)?.where_cond(&zero, &log_probs)?;
        let per_sample = twohot_w.mul(&safe_lp)?.sum(1, false)?.neg()?;
        if let Some(w) = weights {
            if w.dims() != [b] || w.device() != logits.device() {
                return Err(OmniError::Invalid(format!(
                    "twohot_loss_with_indices: weights ({:?}, {:?}) != ([{b}], {:?})",
                    w.dims(),
                    w.device(),
                    logits.device()
                )));
            }
            let w_f32 = match_dtype(&w.detach(), DType::F32)?;
            Ok(per_sample.mul(&w_f32)?.mean_all()?)
        } else {
            Ok(per_sample.mean_all()?)
        }
    })
}
