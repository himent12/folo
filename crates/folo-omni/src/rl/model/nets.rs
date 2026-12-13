//! MLP trunks, TD-MPC2 [`simnorm`], [`OmniPolicyHead`], state-value distributional critics
//! ([`OmniCriticNet`], [`OmniCriticEnsemble`]), and discrete action-value distributional critics
//! ([`OmniQCriticNet`], [`OmniQCriticEnsemble`]).
//!
//! 100% `wasm32-unknown-unknown`-clean.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_autocast};
use folo_nn::{Forward, LayerNorm, Linear, Module};
use folo_world::WorldActionConfig;

use crate::error::{OmniError, Result, ensure_omni};
use crate::model::ops::match_dtype;

use super::super::config::OmniActorCriticConfig;
use super::super::dist::OmniPolicyDist;
use super::validate_feature_input;

/// Small output-layer weight std so step-0 discrete policies are near-uniform and step-0
/// continuous policies are near-zero-mean.
const ACTOR_OUT_INIT_STD: f32 = 0.01;

/// TD-MPC2 Simplicial Normalization (`SimNorm`): projects `[B, D]` into `groups` probability
/// simplices of width `D / groups >= 2` via `softmax(dim = -1)` in strict `F32`, smoothly bounding
/// latent norms without sacrificing differentiability.
///
/// When `groups == 0`, returns `x.clone()` unchanged (legacy compatibility).
pub fn simnorm(x: &Tensor, groups: usize) -> Result<Tensor> {
    if groups == 0 {
        return Ok(x.clone());
    }
    let (b, d) = x.dims2().map_err(|_| {
        OmniError::Invalid(format!("simnorm: expected 2-D [B, D] tensor, got {:?}", x.dims()))
    })?;
    ensure_omni!(b > 0 && d > 0, "simnorm: batch and feature dims must be >= 1, got [{b}, {d}]");
    ensure_omni!(x.dtype().is_float(), "simnorm: input must be floating-point, got {}", x.dtype());
    ensure_omni!(
        d.is_multiple_of(groups),
        "simnorm: feature width ({d}) must be divisible by groups ({groups})"
    );
    let v = d / groups;
    ensure_omni!(v >= 2, "simnorm: simplex width d / groups ({d} / {groups} = {v}) must be >= 2");
    let orig_dt = x.dtype();
    let out_f32 = with_autocast(false, || -> Result<Tensor> {
        let xf = match_dtype(x, DType::F32)?;
        Ok(xf.reshape([b, groups, v])?.softmax(2)?.reshape([b, d])?)
    })?;
    match_dtype(&out_f32, orig_dt)
}

/// Single `Linear -> LayerNorm -> SiLU` MLP block used in Actor and Critic trunks.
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

    /// Forward `Linear -> LayerNorm` without SiLU, used as the penultimate layer when TD-MPC2
    /// [`simnorm`] serves as the layer's simplicial activation.
    fn forward_norm(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.linear.forward(x)?;
        Ok(self.norm.forward(&h)?)
    }
}

/// Run an MLP hidden trunk: `Linear -> LayerNorm -> SiLU` on all layers when `simnorm_groups == 0`,
/// or `Linear -> LayerNorm -> SimNorm` on the final hidden layer when `simnorm_groups > 0`
/// (matching TD-MPC2 so `SimNorm` acts as the penultimate simplicial activation rather than
/// squashing negative pre-activations through `SiLU` before `softmax`).
fn forward_mlp_trunk(layers: &[MlpLayer], x: &Tensor, simnorm_groups: usize) -> Result<Tensor> {
    let n = layers.len();
    let mut h = x.clone();
    for (i, layer) in layers.iter().enumerate() {
        if simnorm_groups > 0 && i + 1 == n {
            h = simnorm(&layer.forward_norm(&h)?, simnorm_groups)?;
        } else {
            h = layer.forward(&h)?;
        }
    }
    Ok(h)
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

/// LayerNorm + SiLU (+ optional [`simnorm`]) Actor head outputting either a DreamerV3 unimix
/// categorical policy (discrete) or a bounded tanh-squashed Gaussian policy (continuous).
pub struct OmniPolicyHead {
    action: WorldActionConfig,
    feature_dim: usize,
    unimix: f32,
    log_std_min: f32,
    log_std_max: f32,
    simnorm_groups: usize,
    layers: Vec<MlpLayer>,
    head: PolicyOutHead,
}

fn build_mlp_layers(cfg: &OmniActorCriticConfig, rng: &mut Rng) -> Result<Vec<MlpLayer>> {
    let mut layers = Vec::with_capacity(cfg.num_layers);
    let mut in_dim = cfg.feature_dim;
    for _ in 0..cfg.num_layers {
        layers.push(MlpLayer::new(in_dim, cfg.hidden_dim, rng)?);
        in_dim = cfg.hidden_dim;
    }
    Ok(layers)
}

fn small_out_linear(out_dim: usize, in_dim: usize, rng: &mut Rng) -> Result<Linear> {
    let w = Tensor::randn([out_dim, in_dim], 0.0, ACTOR_OUT_INIT_STD, rng).requires_grad_();
    let b = Tensor::zeros([out_dim]).requires_grad_();
    Ok(Linear::from_tensors(w, Some(b))?)
}

fn zero_out_linear(out_dim: usize, in_dim: usize) -> Result<Linear> {
    let w = Tensor::zeros([out_dim, in_dim]).requires_grad_();
    let b = Tensor::zeros([out_dim]).requires_grad_();
    Ok(Linear::from_tensors(w, Some(b))?)
}

impl OmniPolicyHead {
    /// Construct a fresh [`OmniPolicyHead`] with small-gain output projection initialization.
    pub fn new(cfg: &OmniActorCriticConfig, rng: &mut Rng) -> Result<Self> {
        cfg.validate()?;
        let layers = build_mlp_layers(cfg, rng)?;
        let head = match cfg.action {
            WorldActionConfig::Discrete { num_actions } => {
                PolicyOutHead::Discrete { out: small_out_linear(num_actions, cfg.hidden_dim, rng)? }
            }
            WorldActionConfig::Continuous { dim } => PolicyOutHead::Continuous {
                mean_out: small_out_linear(dim, cfg.hidden_dim, rng)?,
                log_std_out: small_out_linear(dim, cfg.hidden_dim, rng)?,
            },
        };
        Ok(Self {
            action: cfg.action.clone(),
            feature_dim: cfg.feature_dim,
            unimix: cfg.unimix,
            log_std_min: cfg.log_std_min,
            log_std_max: cfg.log_std_max,
            simnorm_groups: cfg.simnorm_groups,
            layers,
            head,
        })
    }

    /// Initialize the first projection from frozen training observations only.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn calibrate_input<'a>(&self, rows: impl Iterator<Item = &'a [f32]>) -> Result<()> {
        let _guard = folo_core::no_grad();
        let d = self.feature_dim;
        let mut mean = vec![0_f64; d];
        let mut m2 = vec![0_f64; d];
        let mut count = 0_f64;
        for row in rows {
            ensure_omni!(row.len() == d, "actor input width mismatch");
            count += 1.;
            for (j, &x) in row.iter().enumerate() {
                ensure_omni!(x.is_finite(), "non-finite replay feature");
                let x = f64::from(x);
                let delta = x - mean[j];
                mean[j] += delta / count;
                m2[j] += delta * (x - mean[j]);
            }
        }
        ensure_omni!(count > 0., "no replay features to calibrate");
        // Keep both the inverse scale and the normalized offset bounded for
        // near-constant features. The shared fold also checks cancellation in F32.
        let std = m2
            .iter()
            .zip(&mean)
            .map(|(&sum, &m)| (sum / count).sqrt().max(1e-3).max(m.abs() / 32.) as f32)
            .collect::<Vec<_>>();
        let mean = mean.into_iter().map(|v| v as f32).collect::<Vec<_>>();
        let center = Tensor::from_slice(&mean, [1, d])?;
        with_autocast(false, || super::offline::fold_input(&self.layers[0].linear, &mean, &std, &center))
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
        let x = match_dtype(features, self.weight_dtype())?;
        let h = forward_mlp_trunk(&self.layers, &x, self.simnorm_groups)?;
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

    /// Embed a linear score over the two signed components of each pair in a
    /// fresh, single-layer actor. LayerNorm sees a zero mean and divides every
    /// coordinate by the same positive scale. SiLU(x) - SiLU(-x) is exactly x.
    /// The optional reversal term uses the nonlinear response on individual axes.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn set_motion_scores(
        &self,
        weights: &[f64],
        pairs: usize,
        reversal: Option<&super::motion::Reversal>,
    ) -> Result<()> {
        let width = 2 * pairs + super::motion::BASIS * usize::from(reversal.is_some());
        let offset = self.feature_dim - 3 * pairs;
        let outputs = self.action.size();
        let mut projection = vec![0.; 2 * width * self.feature_dim];
        let mut scores = vec![0.; outputs * 2 * width];
        // Scale each direction by the norm of its action responses. This keeps
        // unrelated pairs out of LayerNorm, even with many classes.
        let scales: Vec<_> =
            weights.chunks_exact(outputs).map(|row| row.iter().map(|x| x * x).sum::<f64>().sqrt()).collect();
        let peak = scales.iter().copied().fold(0., f64::max);
        ensure_omni!(
            peak.is_finite() && peak > 0.0,
            "no usable link between object motion and logged rewards"
        );
        let gain = 2. * (outputs as f64 / (2 * pairs) as f64).sqrt();
        for (j, row) in weights.chunks_exact(outputs).enumerate() {
            if scales[j] == 0. {
                continue;
            }
            let scale = (scales[j] / peak) as f32;
            projection[j * self.feature_dim + offset + j] = scale;
            projection[(j + width) * self.feature_dim + offset + j] = -scale;
            for (a, weight) in row.iter().enumerate() {
                let at = a * 2 * width + j;
                scores[at] = (gain * weight / scales[j]) as f32;
                scores[at + width] = -scores[at];
            }
        }
        if let Some(response) = reversal {
            // Four signed axes and a shared penalty for inactive actions.
            // Bias each directional unit by half the radius. Only a target
            // within 60 degrees of that axis activates its positive side.
            let mut gamma = vec![1.; 2 * width];
            for (idx, axis) in [-1_i8, 1, -2, 2, 0].into_iter().enumerate() {
                let j = 2 * pairs + idx;
                let r = offset + 2 * pairs + response.pair;
                if axis == 0 {
                    projection[j * self.feature_dim + r] = 1.;
                } else {
                    let c = offset + response.pair + usize::from(axis.abs() == 2) * pairs;
                    projection[j * self.feature_dim + c] = f32::from(axis.signum());
                    projection[j * self.feature_dim + r] = -0.5;
                    gamma[j] = 8.;
                    gamma[j + width] = 8.;
                }
                for c in [offset + response.pair, offset + pairs + response.pair, r] {
                    projection[(j + width) * self.feature_dim + c] = -projection[j * self.feature_dim + c];
                }
                for (a, factors) in response.factors.iter().enumerate() {
                    let at = a * 2 * width + j;
                    scores[at] = -(gain as f32) * 0.5 * factors[idx];
                    if axis == 0 {
                        scores[at + width] = -scores[at];
                    }
                }
            }
            let _guard = folo_core::no_grad();
            self.layers[0]
                .norm
                .weight
                .as_ref()
                .expect("affine LayerNorm")
                .copy_from(&Tensor::from_vec(gamma, [2 * width])?)?;
        }
        self.set_motion_projection(projection, vec![0.; 2 * width], scores)
    }

    // Both replay fits build a fresh, one-layer policy on CPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub(in crate::rl) fn set_motion_projection(
        &self,
        projection: Vec<f32>,
        bias: Vec<f32>,
        scores: Vec<f32>,
    ) -> Result<()> {
        let _guard = folo_core::no_grad();
        let width = bias.len();
        let hidden = &self.layers[0].linear;
        hidden.weight.copy_from(&Tensor::from_vec(projection, [width, self.feature_dim])?)?;
        if let Some(b) = &hidden.bias {
            b.copy_from(&Tensor::from_vec(bias, [width])?)?;
        }
        let out = match &self.head {
            PolicyOutHead::Discrete { out } => out,
            PolicyOutHead::Continuous { mean_out, .. } => mean_out,
        };
        out.weight.copy_from(&Tensor::from_vec(scores, [self.action.size(), width])?)?;
        Ok(())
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

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn calibrated_actor_matches_centered_replay_including_constant_channels() {
        let cfg = OmniActorCriticConfig { feature_dim: 3, hidden_dim: 8, ..Default::default() };
        let actor = OmniPolicyHead::new(&cfg, &mut Rng::seed(17)).unwrap();
        let layer = &actor.layers[0].linear;
        let expected = layer
            .forward(&Tensor::from_slice(&[-1., 0., 1., 1., 0., -1.], [2, 3]).unwrap())
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        let rows = [[1_f32, 1., 5.], [5., 1., 3.]];
        actor.calibrate_input(rows.iter().map(|row| row.as_slice())).unwrap();
        let actual = layer
            .forward(&Tensor::from_slice(rows.as_flattened(), [2, 3]).unwrap())
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        assert!(actor.calibrate_input(std::iter::empty()).is_err());
        assert!(actor.calibrate_input(std::iter::once([0., f32::NAN, 0.].as_slice())).is_err());
    }
}

/// Single state-value distributional Critic network: `num_layers` × (`Linear -> LayerNorm -> SiLU`)
/// (+ optional [`simnorm`]) -> zero-initialised `Linear(hidden_dim -> num_bins)` outputting
/// [`folo_world::SymlogTwoHot`] logits.
pub struct OmniCriticNet {
    simnorm_groups: usize,
    layers: Vec<MlpLayer>,
    out: Linear,
}

impl OmniCriticNet {
    fn new(cfg: &OmniActorCriticConfig, rng: &mut Rng) -> Result<Self> {
        let layers = build_mlp_layers(cfg, rng)?;
        let out = zero_out_linear(cfg.twohot.num_bins, cfg.hidden_dim)?;
        Ok(Self { simnorm_groups: cfg.simnorm_groups, layers, out })
    }

    fn forward_logits(&self, x: &Tensor) -> Result<Tensor> {
        let h = forward_mlp_trunk(&self.layers, x, self.simnorm_groups)?;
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

/// Ensemble of `num_critics` independent state-value distributional [`OmniCriticNet`]s.
pub struct OmniCriticEnsemble {
    nets: Vec<OmniCriticNet>,
}

impl OmniCriticEnsemble {
    pub(super) fn new(cfg: &OmniActorCriticConfig, rng: &mut Rng) -> Result<Self> {
        let mut nets = Vec::with_capacity(cfg.num_critics);
        for _ in 0..cfg.num_critics {
            nets.push(OmniCriticNet::new(cfg, rng)?);
        }
        Ok(Self { nets })
    }

    /// Empty placeholder ensemble used when `OmniActorCriticConfig::use_q_critic == true`.
    pub(super) fn empty() -> Self {
        Self { nets: Vec::new() }
    }

    /// Number of critics in this ensemble.
    pub fn len(&self) -> usize {
        self.nets.len()
    }

    /// True if empty (only when `use_q_critic == true` and Q-critics are active instead).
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
        ensure_omni!(
            !self.nets.is_empty(),
            "OmniCriticEnsemble::forward_logits: ensemble is empty (use q_critics when use_q_critic = true)"
        );
        validate_feature_input(features, feature_dim, self.device(), "OmniCriticEnsemble::forward_logits")?;
        let x = match_dtype(features, self.weight_dtype())?;
        self.nets.iter().map(|net| net.forward_logits(&x)).collect()
    }
}

impl Module for OmniCriticEnsemble {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (i, net) in self.nets.iter().enumerate() {
            f(&i.to_string(), net);
        }
    }
}

/// Single discrete action-value distributional Critic network:
/// `num_layers` × (`Linear -> LayerNorm -> SiLU`) (+ optional [`simnorm`]) -> zero-initialised
/// `Linear(hidden_dim -> num_actions * num_bins)` reshaped to `[B, num_actions, num_bins]`
/// [`folo_world::SymlogTwoHot`] Q-value logits.
pub struct OmniQCriticNet {
    num_actions: usize,
    num_bins: usize,
    simnorm_groups: usize,
    layers: Vec<MlpLayer>,
    out: Linear,
}

impl OmniQCriticNet {
    fn new(cfg: &OmniActorCriticConfig, rng: &mut Rng) -> Result<Self> {
        let WorldActionConfig::Discrete { num_actions } = cfg.action else {
            return Err(OmniError::Invalid("OmniQCriticNet: requires WorldActionConfig::Discrete".into()));
        };
        let layers = build_mlp_layers(cfg, rng)?;
        let out = zero_out_linear(num_actions * cfg.twohot.num_bins, cfg.hidden_dim)?;
        Ok(Self {
            num_actions,
            num_bins: cfg.twohot.num_bins,
            simnorm_groups: cfg.simnorm_groups,
            layers,
            out,
        })
    }

    /// Forward pass producing `[B, num_actions, num_bins]` symlog two-hot Q-logits.
    pub fn forward_q_logits(&self, x: &Tensor) -> Result<Tensor> {
        let (b, _) = x.dims2()?;
        let h = forward_mlp_trunk(&self.layers, x, self.simnorm_groups)?;
        let flat = self.out.forward(&h)?;
        Ok(flat.reshape([b, self.num_actions, self.num_bins])?)
    }
}

impl Module for OmniQCriticNet {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (i, layer) in self.layers.iter().enumerate() {
            f(&format!("layers.{i}"), layer);
        }
        f("out", &self.out);
    }
}

/// Ensemble of `num_critics` independent discrete action-value distributional [`OmniQCriticNet`]s
/// outputting `[B, num_actions, num_bins]` symlog two-hot Q-distributions per critic.
pub struct OmniQCriticEnsemble {
    nets: Vec<OmniQCriticNet>,
    num_actions: usize,
    num_bins: usize,
}

impl OmniQCriticEnsemble {
    pub(super) fn new(cfg: &OmniActorCriticConfig, rng: &mut Rng) -> Result<Self> {
        let WorldActionConfig::Discrete { num_actions } = cfg.action else {
            return Err(OmniError::Invalid(
                "OmniQCriticEnsemble: requires WorldActionConfig::Discrete".into(),
            ));
        };
        let mut nets = Vec::with_capacity(cfg.num_critics);
        for _ in 0..cfg.num_critics {
            nets.push(OmniQCriticNet::new(cfg, rng)?);
        }
        Ok(Self { nets, num_actions, num_bins: cfg.twohot.num_bins })
    }

    /// Number of Q-critics in this ensemble.
    pub fn len(&self) -> usize {
        self.nets.len()
    }

    /// True if empty (never true for validated Q-critic ensembles).
    pub fn is_empty(&self) -> bool {
        self.nets.is_empty()
    }

    /// Discrete action count `A`.
    pub fn num_actions(&self) -> usize {
        self.num_actions
    }

    /// Two-hot distributional bin count `K`.
    pub fn num_bins(&self) -> usize {
        self.num_bins
    }

    /// Floating weight dtype of this ensemble.
    pub fn weight_dtype(&self) -> DType {
        Module::dtype(self)
    }

    /// Device holding this ensemble's parameters.
    pub fn device(&self) -> Device {
        self.named_tensors().first().map_or(Device::Cpu, |nt| nt.tensor.device())
    }

    /// Forward every Q-critic in the ensemble, returning `num_critics` `[B, A, num_bins]` tensors.
    pub fn forward_q_logits(&self, features: &Tensor, feature_dim: usize) -> Result<Vec<Tensor>> {
        validate_feature_input(
            features,
            feature_dim,
            self.device(),
            "OmniQCriticEnsemble::forward_q_logits",
        )?;
        let x = match_dtype(features, self.weight_dtype())?;
        self.nets.iter().map(|net| net.forward_q_logits(&x)).collect()
    }
}

impl super::OmniActorCritic {
    /// Every trunk starts with a biased projection since num_layers is at least one.
    pub(super) fn input_projections(&self) -> impl Iterator<Item = &Linear> {
        let values =
            self.critics.nets.iter().chain(&self.target_critics.nets).map(|net| &net.layers[0].linear);
        let actions = self
            .q_critics
            .iter()
            .chain(&self.target_q_critics)
            .flat_map(|ensemble| &ensemble.nets)
            .map(|net| &net.layers[0].linear);
        std::iter::once(&self.actor.layers[0].linear).chain(values).chain(actions)
    }
}

impl Module for OmniQCriticEnsemble {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (i, net) in self.nets.iter().enumerate() {
            f(&i.to_string(), net);
        }
    }
}
