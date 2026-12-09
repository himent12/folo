//! DreamerV3 / TD-MPC2 object- and memory-aware Actor-Critic networks ([`OmniPolicyHead`],
//! [`OmniPolicyDist`], [`OmniCriticNet`], [`OmniCriticEnsemble`], [`OmniActorCritic`]).
//!
//! All forward passes, distribution log-probs/entropies, distributional decoding, and sub-ms
//! reflex action selection compile cleanly to `wasm32-unknown-unknown`.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::{Action, ActionSpace};
use folo_nn::{Forward, LayerNorm, Linear, Module};
use folo_world::{SymlogTwoHot, WorldActionConfig, symexp, symlog};

use crate::engine::{BatchedOmniState, OmniRolloutState};
use crate::error::{OmniError, Result};
use crate::model::FoloOmniModel;
use crate::model::ops::match_dtype;

use super::config::{OmniActorCriticConfig, OmniCriticAgg};
pub use super::dist::OmniPolicyDist;
use super::dist::validate_action_space_bounds;
use super::features::{extract_rl_features_from_batched_state, extract_rl_features_from_state};
use super::returns::ReturnNormalizer;

/// Small output-layer weight std so step-0 discrete policies are near-uniform and step-0
/// continuous policies are near-zero-mean.
const ACTOR_OUT_INIT_STD: f32 = 0.01;

/// Single `Linear -> LayerNorm -> SiLU` MLP block used in both Actor and Critic trunks.
pub struct MlpLayer {
    /// Affine projection (`in_dim -> out_dim`).
    pub linear: Linear,
    /// LayerNorm over `out_dim`.
    pub norm: LayerNorm,
}

impl MlpLayer {
    fn new(in_dim: usize, out_dim: usize, rng: &mut Rng) -> Result<Self> {
        let linear = Linear::new(in_dim, out_dim, true, rng);
        let norm = LayerNorm::new(out_dim)?;
        Ok(Self { linear, norm })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.linear.forward(x)?;
        Ok(self.norm.forward(&h)?.silu()?)
    }
}

impl Module for MlpLayer {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("linear", &self.linear);
        f("norm", &self.norm);
    }
}

enum PolicyOutHead {
    Discrete { out: Linear },
    Continuous { mean_out: Linear, log_std_out: Linear },
}

/// LayerNorm + SiLU Actor head outputting either a DreamerV3 unimix categorical policy (discrete)
/// or a bounded tanh-squashed Gaussian policy (continuous).
pub struct OmniPolicyHead {
    action: WorldActionConfig,
    feature_dim: usize,
    unimix: f32,
    log_std_min: f32,
    log_std_max: f32,
    layers: Vec<MlpLayer>,
    head: PolicyOutHead,
}

impl OmniPolicyHead {
    /// Construct a fresh [`OmniPolicyHead`] with small-gain output projection initialization.
    pub fn new(cfg: &OmniActorCriticConfig, rng: &mut Rng) -> Result<Self> {
        cfg.validate()?;
        let mut layers = Vec::with_capacity(cfg.num_layers);
        let mut in_dim = cfg.feature_dim;
        for _ in 0..cfg.num_layers {
            layers.push(MlpLayer::new(in_dim, cfg.hidden_dim, rng)?);
            in_dim = cfg.hidden_dim;
        }
        let head = match cfg.action {
            WorldActionConfig::Discrete { num_actions } => {
                let w = Tensor::randn([num_actions, cfg.hidden_dim], 0.0, ACTOR_OUT_INIT_STD, rng)
                    .requires_grad_();
                let b = Tensor::zeros([num_actions]).requires_grad_();
                PolicyOutHead::Discrete { out: Linear::from_tensors(w, Some(b))? }
            }
            WorldActionConfig::Continuous { dim } => {
                let mw = Tensor::randn([dim, cfg.hidden_dim], 0.0, ACTOR_OUT_INIT_STD, rng).requires_grad_();
                let mb = Tensor::zeros([dim]).requires_grad_();
                let sw = Tensor::randn([dim, cfg.hidden_dim], 0.0, ACTOR_OUT_INIT_STD, rng).requires_grad_();
                let sb = Tensor::zeros([dim]).requires_grad_();
                PolicyOutHead::Continuous {
                    mean_out: Linear::from_tensors(mw, Some(mb))?,
                    log_std_out: Linear::from_tensors(sw, Some(sb))?,
                }
            }
        };
        Ok(Self {
            action: cfg.action.clone(),
            feature_dim: cfg.feature_dim,
            unimix: cfg.unimix,
            log_std_min: cfg.log_std_min,
            log_std_max: cfg.log_std_max,
            layers,
            head,
        })
    }

    /// Floating weight dtype of this Actor head.
    pub fn weight_dtype(&self) -> DType {
        Module::dtype(self)
    }

    /// Device on which this Actor head resides.
    pub fn device(&self) -> Device {
        self.named_tensors().first().map_or(Device::Cpu, |nt| nt.tensor.device())
    }

    /// Forward pass mapping `[B, feature_dim]` state features into an [`OmniPolicyDist`] (with
    /// distribution parameters promoted to `F32` for AMP-safe log-prob/entropy math).
    pub fn forward_dist(&self, features: &Tensor) -> Result<OmniPolicyDist> {
        validate_feature_input(features, self.feature_dim, self.device(), "OmniPolicyHead::forward_dist")?;
        let mut h = match_dtype(features, self.weight_dtype())?;
        for layer in &self.layers {
            h = layer.forward(&h)?;
        }
        match &self.head {
            PolicyOutHead::Discrete { out } => {
                let logits = out.forward(&h)?;
                let logits_f32 = with_autocast(false, || match_dtype(&logits, DType::F32))?;
                Ok(OmniPolicyDist::Discrete { logits: logits_f32, unimix: self.unimix })
            }
            PolicyOutHead::Continuous { mean_out, log_std_out } => {
                let mean = mean_out.forward(&h)?;
                let log_std = log_std_out.forward(&h)?;
                let (mean_f32, log_std_f32) = with_autocast(false, || -> Result<(Tensor, Tensor)> {
                    Ok((match_dtype(&mean, DType::F32)?, match_dtype(&log_std, DType::F32)?))
                })?;
                Ok(OmniPolicyDist::Continuous {
                    mean: mean_f32,
                    log_std: log_std_f32,
                    log_std_min: self.log_std_min,
                    log_std_max: self.log_std_max,
                })
            }
        }
    }

    /// Action specification of this policy head.
    pub fn action_config(&self) -> &WorldActionConfig {
        &self.action
    }
}

impl Module for OmniPolicyHead {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (i, layer) in self.layers.iter().enumerate() {
            f(&format!("layers.{i}"), layer);
        }
        match &self.head {
            PolicyOutHead::Discrete { out } => f("out", out),
            PolicyOutHead::Continuous { mean_out, log_std_out } => {
                f("mean_out", mean_out);
                f("log_std_out", log_std_out);
            }
        }
    }
}

/// Single distributional Critic network: `num_layers` × (`Linear -> LayerNorm -> SiLU`) ->
/// zero-initialised `Linear(hidden_dim -> num_bins)` outputting [`SymlogTwoHot`] logits.
pub struct OmniCriticNet {
    layers: Vec<MlpLayer>,
    out: Linear,
}

impl OmniCriticNet {
    fn new(cfg: &OmniActorCriticConfig, rng: &mut Rng) -> Result<Self> {
        let mut layers = Vec::with_capacity(cfg.num_layers);
        let mut in_dim = cfg.feature_dim;
        for _ in 0..cfg.num_layers {
            layers.push(MlpLayer::new(in_dim, cfg.hidden_dim, rng)?);
            in_dim = cfg.hidden_dim;
        }
        // DreamerV3 zero-init output projection so initial V_k(s) == 0.0 identically.
        let out_w = Tensor::zeros([cfg.twohot.num_bins, cfg.hidden_dim]).requires_grad_();
        let out_b = Tensor::zeros([cfg.twohot.num_bins]).requires_grad_();
        let out = Linear::from_tensors(out_w, Some(out_b))?;
        Ok(Self { layers, out })
    }

    fn forward_logits(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.clone();
        for layer in &self.layers {
            h = layer.forward(&h)?;
        }
        Ok(self.out.forward(&h)?)
    }
}

impl Module for OmniCriticNet {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (i, layer) in self.layers.iter().enumerate() {
            f(&format!("layers.{i}"), layer);
        }
        f("out", &self.out);
    }
}

/// Ensemble of `num_critics` independent distributional [`OmniCriticNet`]s.
pub struct OmniCriticEnsemble {
    nets: Vec<OmniCriticNet>,
}

impl OmniCriticEnsemble {
    fn new(cfg: &OmniActorCriticConfig, rng: &mut Rng) -> Result<Self> {
        let mut nets = Vec::with_capacity(cfg.num_critics);
        for _ in 0..cfg.num_critics {
            nets.push(OmniCriticNet::new(cfg, rng)?);
        }
        Ok(Self { nets })
    }

    /// Number of critics in this ensemble.
    pub fn len(&self) -> usize {
        self.nets.len()
    }

    /// True if empty (never true for validated ensembles).
    pub fn is_empty(&self) -> bool {
        self.nets.is_empty()
    }

    /// Floating weight dtype of this ensemble.
    pub fn weight_dtype(&self) -> DType {
        Module::dtype(self)
    }

    /// Device holding this ensemble's parameters.
    pub fn device(&self) -> Device {
        self.named_tensors().first().map_or(Device::Cpu, |nt| nt.tensor.device())
    }

    /// Forward every critic in the ensemble, returning `num_critics` `[B, num_bins]` logit tensors.
    pub fn forward_logits(&self, features: &Tensor, feature_dim: usize) -> Result<Vec<Tensor>> {
        validate_feature_input(features, feature_dim, self.device(), "OmniCriticEnsemble::forward_logits")?;
        let x = match_dtype(features, self.weight_dtype())?;
        let mut out = Vec::with_capacity(self.nets.len());
        for net in &self.nets {
            out.push(net.forward_logits(&x)?);
        }
        Ok(out)
    }
}

impl Module for OmniCriticEnsemble {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (i, net) in self.nets.iter().enumerate() {
            f(&i.to_string(), net);
        }
    }
}

/// Unified DreamerV3 / TD-MPC2 Object- & Memory-Aware Actor-Critic for [`FoloOmniModel`].
///
/// Bundles:
/// - [`OmniPolicyHead`] (`actor`): LayerNorm + SiLU discrete unimix or continuous tanh-Gaussian policy,
/// - [`OmniCriticEnsemble`] (`critics`): twin/ensemble [`SymlogTwoHot`] distributional critics,
/// - [`OmniCriticEnsemble`] (`target_critics`): slow-EMA target distributional critics (`requires_grad = false`),
/// - [`ReturnNormalizer`] (`return_normalizer`): DreamerV3 5th/95th percentile return normalizer.
pub struct OmniActorCritic {
    config: OmniActorCriticConfig,
    /// Trainable Actor policy head.
    pub actor: OmniPolicyHead,
    /// Trainable distributional Critic ensemble.
    pub critics: OmniCriticEnsemble,
    /// Slow-EMA target distributional Critic ensemble (`requires_grad = false`).
    pub target_critics: OmniCriticEnsemble,
    /// DreamerV3 5th/95th percentile return normalizer state.
    pub return_normalizer: ReturnNormalizer,
    /// Cached device-resident `[1, num_bins]` `F32` bin centers (excluded from `.folo` weights).
    bins_f32: Tensor,
    /// Cached device-resident `[1, num_bins]` `F32` bin indices `0..num_bins` (excluded from `.folo`).
    idx_grid_f32: Tensor,
}

impl OmniActorCritic {
    /// Construct a fresh [`OmniActorCritic`] with small-gain Actor output init, zero-init Critic
    /// output projections (`V_k(s) == 0.0`), and `target_critics` initialized identically to `critics`.
    pub fn new(config: OmniActorCriticConfig, rng: &mut Rng) -> Result<Self> {
        config.validate()?;
        let actor = OmniPolicyHead::new(&config, rng)?;
        let critics = OmniCriticEnsemble::new(&config, rng)?;
        let target_critics = OmniCriticEnsemble::new(&config, &mut Rng::seed(0))?;
        {
            let _ng = no_grad();
            for (dst, src) in target_critics.named_tensors().iter().zip(critics.named_tensors()) {
                dst.tensor.copy_from(&src.tensor)?;
                dst.tensor.set_requires_grad(false);
            }
        }
        target_critics.eval();

        let bins_f32 = build_bin_centers_tensor(config.twohot, Device::Cpu)?;
        let idx_grid_f32 = build_bin_index_tensor(config.twohot, Device::Cpu)?;
        Ok(Self {
            config,
            actor,
            critics,
            target_critics,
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

    /// Mark `target_critics` parameters non-differentiable and eval mode (called after weight load).
    pub(crate) fn freeze_target_critics(&self) {
        self.target_critics.eval();
        for nt in self.target_critics.named_tensors() {
            nt.tensor.set_requires_grad(false);
        }
    }

    /// Deep-copy structure, weights (actor, critics, target_critics), and `return_normalizer` onto
    /// the same device and dtype.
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

    /// Evaluate the live Actor on `[B, feature_dim]` state features.
    pub fn forward_actor(&self, features: &Tensor) -> Result<OmniPolicyDist> {
        self.actor.forward_dist(features)
    }

    /// Evaluate all live distributional critics on `[B, feature_dim]`, returning `num_critics`
    /// raw `[B, num_bins]` logit tensors.
    pub fn forward_critic_logits(&self, features: &Tensor) -> Result<Vec<Tensor>> {
        self.critics.forward_logits(features, self.config.feature_dim)
    }

    /// Evaluate all slow-EMA target distributional critics on `[B, feature_dim]` under `no_grad`.
    pub fn forward_target_critic_logits(&self, features: &Tensor) -> Result<Vec<Tensor>> {
        let _ng = no_grad();
        self.target_critics.forward_logits(features, self.config.feature_dim)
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

    /// Aggregate per-critic value estimates `Vec<[B]>` via [`OmniCriticAgg::Min`] or
    /// [`OmniCriticAgg::Mean`].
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

    /// Predict live ensemble aggregated state values `[B]` in `F32`.
    pub fn predict_value(&self, features: &Tensor) -> Result<Tensor> {
        let logits_list = self.forward_critic_logits(features)?;
        let mut vals = Vec::with_capacity(logits_list.len());
        for logits in &logits_list {
            vals.push(self.decode_critic_logits(logits)?);
        }
        self.aggregate_values(&vals)
    }

    /// Predict slow-EMA target ensemble aggregated state values `[B]` in `F32` under `no_grad`.
    pub fn predict_target_value(&self, features: &Tensor) -> Result<Tensor> {
        let _ng = no_grad();
        let logits_list = self.forward_target_critic_logits(features)?;
        let mut vals = Vec::with_capacity(logits_list.len());
        for logits in &logits_list {
            vals.push(self.decode_critic_logits(logits)?);
        }
        self.aggregate_values(&vals)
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

    /// Update slow-EMA `target_critics` in place: `target <- (1 - tau) * target + tau * live`.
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
            for (dst, src) in self.target_critics.named_tensors().iter().zip(self.critics.named_tensors()) {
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
    /// [`OmniRolloutState`] (reusing `FoloOmniModel`'s shared perception pyramid and cached `prev_n3`).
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
        let feats = extract_rl_features_from_state(omni, state)?;
        let dist = self.forward_actor(feats.as_tensor())?;
        let mut actions =
            if greedy { dist.greedy_actions(action_space)? } else { dist.sample_actions(action_space, rng)? };
        actions.pop().ok_or_else(|| OmniError::Invalid("OmniActorCritic::select_action: empty batch".into()))
    }

    /// Batched action selection over `active_branches` (`<= state.batch_size`) of a
    /// [`BatchedOmniState`] (used by TD-MPC2 Policy-Guided MPC and imagination rollouts).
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
        let feats = extract_rl_features_from_batched_state(omni, state, Some(active_branches))?;
        let dist = self.forward_actor(feats.as_tensor())?;
        if greedy { dist.greedy_actions(action_space) } else { dist.sample_actions(action_space, rng) }
    }
}

impl Module for OmniActorCritic {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("actor", &self.actor);
        f("critics", &self.critics);
        f("target_critics", &self.target_critics);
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

fn validate_feature_input(features: &Tensor, expected_dim: usize, device: Device, op: &str) -> Result<()> {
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
