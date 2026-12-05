//! Linear Rectified Flow training objective with logit-normal time sampling, context noise augmentation,
//! optional classifier-free guidance (CFG) action dropout, and auxiliary symlog reward & done losses.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_autocast};
use serde::{Deserialize, Serialize};

use crate::config::WorldActionConfig;
use crate::error::{Result, WorldError};
use crate::model::{WorldModel, symlog};

/// Hyperparameters for [`FlowObjective`].
///
/// Deserializing a legacy JSON config that omits newer fields (`t_zero_prob`, `x1_loss_weighting`,
/// `done_pos_weight`, `aux_low_t_weighting`, `l1_loss_weight`, `edge_loss_weight`) preserves prior
/// objective semantics (`0.0`, `false`, `1.0`, `false`, `0.0`, `0.0`) so resumed checkpoints keep
/// their exact loss and RNG sequence, while [`FlowObjectiveConfig::default`] provides the recommended
/// defaults for fresh runs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlowObjectiveConfig {
    /// Mean `mu` of the logit-normal flow-time distribution `u ~ N(mu, sigma^2)`, `t = sigmoid(u)`.
    #[serde(default = "default_logit_normal_mean")]
    pub logit_normal_mean: f32,
    /// Standard deviation `sigma > 0` of the logit-normal flow-time distribution.
    #[serde(default = "default_logit_normal_std")]
    pub logit_normal_std: f32,
    /// Probability of sampling exact `t = 0.0` so step-0 of 1-step and few-step Euler rollouts is
    /// densely supervised (`0.0` disables boundary sampling).
    #[serde(default = "default_legacy_t_zero_prob")]
    pub t_zero_prob: f32,
    /// When `true` (default in [`Self::default`]), weight the velocity residual by `(1 - t)` so the flow MSE
    /// operates in clean `x1`-space (`mean(((v_pred - v*) * (1 - t))^2) == mean((x1_hat - x1)^2)`), eliminating
    /// the `1 / (1 - t)^2` (up to 400×) gradient skew near `t = 0.95`.
    #[serde(default = "default_legacy_x1_loss_weighting")]
    pub x1_loss_weighting: bool,
    /// Weight multiplying the zero-anchored smooth Charbonnier L1 `x1`-space loss
    /// `mean(sqrt((x1_hat - x1)^2 + 1e-4) - 1e-2)` (`0.0` disables; default `0.10` in
    /// [`Self::default`], `0.0` for legacy deserialised JSON).
    #[serde(default = "default_legacy_l1_loss_weight")]
    pub l1_loss_weight: f32,
    /// Weight multiplying the spatial-gradient edge-preserving `x1`-space MSE loss on horizontal/vertical
    /// finite differences `dx(x1_hat - x1)` and `dy(x1_hat - x1)` (`0.0` disables; default `0.20` in
    /// [`Self::default`], `0.0` for legacy deserialised JSON).
    #[serde(default = "default_legacy_edge_loss_weight")]
    pub edge_loss_weight: f32,
    /// Probability of applying context noise augmentation (`tau ~ U(0, max_context_noise)`) to a sample.
    #[serde(default = "default_context_noise_prob")]
    pub context_noise_prob: f32,
    /// Upper bound `tau_max` in `[0.0, 1.0]` for context noise augmentation.
    #[serde(default = "default_max_context_noise")]
    pub max_context_noise: f32,
    /// Probability of replacing the action with the CFG null token during training (`0.0` disables dropout).
    #[serde(default = "default_cfg_drop_prob")]
    pub cfg_drop_prob: f32,
    /// Weight multiplying the auxiliary symlog reward MSE loss when reward head & targets are present.
    #[serde(default = "default_reward_loss_weight")]
    pub reward_loss_weight: f32,
    /// Weight multiplying the auxiliary 2-class done cross-entropy loss when done head & targets are present.
    #[serde(default = "default_done_loss_weight")]
    pub done_loss_weight: f32,
    /// Positive-class (`Terminated`) weight multiplier in the 2-class done cross-entropy loss (`> 0.0`,
    /// default `1.0`; paired with `WorldTrainConfig::terminal_oversample = 4` so rare terminations are
    /// lifted via data oversampling without stacking an additional class-weight multiplier).
    #[serde(default = "default_legacy_done_pos_weight")]
    pub done_pos_weight: f32,
    /// When `true` (default in [`Self::default`]), weight per-sample auxiliary reward & done losses by
    /// `(1 - t)` so high-`t` samples where `x_t` leaks ground-truth `x_1` do not dominate auxiliary head
    /// gradients (forcing accurate predictions at `t = 0.0` and low `t`).
    #[serde(default = "default_legacy_aux_low_t_weighting")]
    pub aux_low_t_weighting: bool,
}

fn default_logit_normal_mean() -> f32 {
    0.0
}
fn default_logit_normal_std() -> f32 {
    1.0
}
fn default_legacy_t_zero_prob() -> f32 {
    0.0
}
fn default_legacy_x1_loss_weighting() -> bool {
    false
}
fn default_legacy_l1_loss_weight() -> f32 {
    0.0
}
fn default_legacy_edge_loss_weight() -> f32 {
    0.0
}
fn default_context_noise_prob() -> f32 {
    0.5
}
fn default_max_context_noise() -> f32 {
    0.7
}
fn default_cfg_drop_prob() -> f32 {
    0.1
}
fn default_reward_loss_weight() -> f32 {
    0.5
}
fn default_done_loss_weight() -> f32 {
    0.5
}
fn default_legacy_done_pos_weight() -> f32 {
    1.0
}
fn default_legacy_aux_low_t_weighting() -> bool {
    false
}

impl Default for FlowObjectiveConfig {
    fn default() -> Self {
        Self {
            logit_normal_mean: -0.55,
            logit_normal_std: 1.0,
            t_zero_prob: 0.20,
            x1_loss_weighting: true,
            l1_loss_weight: 0.10,
            edge_loss_weight: 0.20,
            context_noise_prob: 0.15,
            max_context_noise: 0.10,
            cfg_drop_prob: 0.1,
            reward_loss_weight: 0.05,
            done_loss_weight: 0.02,
            done_pos_weight: 1.0,
            aux_low_t_weighting: true,
        }
    }
}

impl FlowObjectiveConfig {
    /// Validate every probability, scale, and weight.
    pub fn validate(&self) -> Result<()> {
        if !self.logit_normal_mean.is_finite()
            || !self.logit_normal_std.is_finite()
            || self.logit_normal_std <= 0.0
        {
            return Err(WorldError::Invalid(format!(
                "invalid logit-normal params mean={}, std={}",
                self.logit_normal_mean, self.logit_normal_std
            )));
        }
        for (name, p) in [
            ("t_zero_prob", self.t_zero_prob),
            ("context_noise_prob", self.context_noise_prob),
            ("max_context_noise", self.max_context_noise),
            ("cfg_drop_prob", self.cfg_drop_prob),
        ] {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(WorldError::Invalid(format!("{name} must be finite and in [0.0, 1.0], got {p}")));
            }
        }
        for (name, w) in [
            ("l1_loss_weight", self.l1_loss_weight),
            ("edge_loss_weight", self.edge_loss_weight),
            ("reward_loss_weight", self.reward_loss_weight),
            ("done_loss_weight", self.done_loss_weight),
        ] {
            if !w.is_finite() || w < 0.0 {
                return Err(WorldError::Invalid(format!("{name} must be finite and >= 0, got {w}")));
            }
        }
        if !self.done_pos_weight.is_finite() || self.done_pos_weight <= 0.0 {
            return Err(WorldError::Invalid(format!(
                "done_pos_weight must be finite and > 0, got {}",
                self.done_pos_weight
            )));
        }
        Ok(())
    }
}

/// Differentiable total loss plus scalar component breakdowns returned by [`FlowObjective::compute_loss`].
#[derive(Debug, Clone)]
pub struct FlowLoss {
    /// Scalar differentiable total loss (`velocity + w_r * reward + w_d * done`).
    pub total: Tensor,
    /// Mean rectified-flow loss (scalar `f32`, including optional weighted Charbonnier L1 and
    /// spatial-gradient edge MSE terms when non-zero).
    pub velocity: f32,
    /// Auxiliary symlog reward MSE (`0.0` when disabled or target absent).
    pub reward: f32,
    /// Auxiliary 2-class done cross-entropy (`0.0` when disabled or target absent).
    pub done: f32,
    /// Total weighted scalar loss value.
    pub total_value: f32,
}

/// On-device scalar loss tensors produced by [`FlowObjective::compute_loss_tensors_with_memory`],
/// allowing multi-step BPTT unrolls to defer host readback until after the full unroll completes.
#[derive(Debug, Clone)]
pub(crate) struct FlowLossTensors {
    pub(crate) total: Tensor,
    pub(crate) velocity: Tensor,
    pub(crate) reward: Option<Tensor>,
    pub(crate) done: Option<Tensor>,
}

impl FlowLossTensors {
    /// Download `[velocity, reward, done, total]` in a single packed GPU->CPU transfer.
    pub(crate) fn download_scalars(&self, device: Device) -> Result<[f32; 4]> {
        let vals = with_autocast(false, || -> Result<Vec<f32>> {
            let zero = || Tensor::zeros_with([1], DType::F32, device);
            let vel = self.velocity.detach().reshape([1])?;
            let rew = match &self.reward {
                Some(r) => r.detach().reshape([1])?,
                None => zero()?,
            };
            let done = match &self.done {
                Some(d) => d.detach().reshape([1])?,
                None => zero()?,
            };
            let tot = self.total.detach().reshape([1])?;
            let packed = Tensor::cat(&[vel, rew, done, tot], 0)?;
            Ok(packed.to_device(Device::Cpu)?.to_vec::<f32>()?)
        })?;
        Ok([vals[0], vals[1], vals[2], vals[3]])
    }
}

/// Linear Rectified Flow training objective.
#[derive(Debug, Clone)]
pub struct FlowObjective {
    config: FlowObjectiveConfig,
}

impl FlowObjective {
    /// Validate `config` and construct a [`FlowObjective`].
    pub fn new(config: FlowObjectiveConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Objective configuration.
    pub fn config(&self) -> &FlowObjectiveConfig {
        &self.config
    }

    /// Compute one Rectified Flow training loss batch:
    ///
    /// - `u ~ N(mu, sigma^2)`, `t = sigmoid(u) in (0, 1)`
    /// - `z0 ~ N(0, I)`, `x_t = (1 - t) * z0 + t * x1`, target `v* = x1 - z0`
    /// - Context noise augmentation: with prob `context_noise_prob`, `tau ~ U(0, tau_max)` and
    ///   `c_tilde = (1 - tau) * c + tau * eps_c`, else `tau = 0`
    /// - Optional CFG action dropout (`cfg_drop_prob`)
    /// - Velocity MSE + optional symlog reward MSE + optional 2-class done cross-entropy (`log_softmax`)
    #[allow(clippy::too_many_arguments)]
    pub fn compute_loss<W: WorldModel + ?Sized>(
        &self,
        model: &W,
        x1: &Tensor,
        context: &Tensor,
        action: &Tensor,
        reward_target: Option<&Tensor>,
        done_target: Option<&Tensor>,
        rng: &mut Rng,
    ) -> Result<FlowLoss> {
        self.compute_loss_with_memory(model, x1, context, action, reward_target, done_target, None, rng)
            .map(|(loss, _)| loss)
    }

    /// Compute one Rectified Flow training loss batch conditioned on an optional incoming recurrent
    /// spatial memory state `memory` (`h_{k-1}`), returning `(loss, memory_out)` so truncated BPTT
    /// can thread gradients through `h_0 -> h_1 -> ... -> h_{K-1}`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_loss_with_memory<W: WorldModel + ?Sized>(
        &self,
        model: &W,
        x1: &Tensor,
        context: &Tensor,
        action: &Tensor,
        reward_target: Option<&Tensor>,
        done_target: Option<&Tensor>,
        memory: Option<&Tensor>,
        rng: &mut Rng,
    ) -> Result<(FlowLoss, Option<Tensor>)> {
        let device = x1.device();
        let (tensors, memory_out) = self.compute_loss_tensors_with_memory(
            model,
            x1,
            context,
            action,
            reward_target,
            done_target,
            memory,
            rng,
        )?;
        let [velocity, reward, done, total_value] = tensors.download_scalars(device)?;
        Ok((FlowLoss { total: tensors.total, velocity, reward, done, total_value }, memory_out))
    }

    /// Compute one Rectified Flow loss step keeping all scalar component tensors on-device (zero
    /// host readbacks) so truncated BPTT can accumulate across steps before one final download.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_loss_tensors_with_memory<W: WorldModel + ?Sized>(
        &self,
        model: &W,
        x1: &Tensor,
        context: &Tensor,
        action: &Tensor,
        reward_target: Option<&Tensor>,
        done_target: Option<&Tensor>,
        memory: Option<&Tensor>,
        rng: &mut Rng,
    ) -> Result<(FlowLossTensors, Option<Tensor>)> {
        let expected_c = model.config().latent_channels;
        let (b, c, h, w) = x1.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "FlowObjective: x1 must be [B, {expected_c}, H, W], got {:?}",
                x1.dims()
            ))
        })?;
        if c != expected_c {
            return Err(WorldError::Invalid(format!(
                "FlowObjective: x1 must have {expected_c} channels, got {c}"
            )));
        }
        let device = x1.device();
        let cfg = &self.config;
        let tau_cap = cfg.max_context_noise.min(model.config().max_context_noise);

        // 1. Logit-normal flow time t = sigmoid(u), u ~ N(mu, sigma^2), with optional exact t = 0.0
        //    boundary sampling so 1-step and step-0 of few-step Euler rollouts are densely supervised.
        let mut u_vals = vec![0.0f32; b];
        rng.fill_normal(&mut u_vals, cfg.logit_normal_mean, cfg.logit_normal_std);
        let t_vals: Vec<f32> = u_vals
            .into_iter()
            .map(|u| {
                if cfg.t_zero_prob > 0.0 && rng.next_f32() < cfg.t_zero_prob {
                    0.0
                } else {
                    (1.0 / (1.0 + (-u).exp())).clamp(1e-4, 0.95)
                }
            })
            .collect();
        let t_dev = to_device_f32(&t_vals, [b], device)?;
        let t_4d = t_dev.reshape([b, 1, 1, 1])?;
        let one_minus_t = t_4d.rsub_scalar(1.0)?;

        // 2. Linear interpolant x_t = (1 - t) * z0 + t * x1, target velocity v* = x1 - z0.
        let x1_f32 = if x1.dtype() == DType::F32 { x1.clone() } else { x1.to_dtype(DType::F32)? };
        let z0 = Tensor::randn_on([b, c, h, w], 0.0, 1.0, DType::F32, device, rng)?;
        let x_t = one_minus_t.mul(&z0)?.add(&t_4d.mul(&x1_f32)?)?;
        let v_target = x1_f32.sub(&z0)?;

        // 3. Context noise augmentation: tau ~ U(0, tau_cap) with prob context_noise_prob.
        let mut tau_vals = vec![0.0f32; b];
        let mut any_noise = false;
        if cfg.context_noise_prob > 0.0 && tau_cap > 0.0 {
            for tv in &mut tau_vals {
                if rng.next_f32() < cfg.context_noise_prob {
                    *tv = rng.uniform(0.0, tau_cap);
                    any_noise = true;
                }
            }
        }
        let tau_dev = to_device_f32(&tau_vals, [b], device)?;
        let ctx_f32 =
            if context.dtype() == DType::F32 { context.clone() } else { context.to_dtype(DType::F32)? };
        let ctx_noisy = if any_noise {
            let eps_c = Tensor::randn_on(ctx_f32.dims(), 0.0, 1.0, DType::F32, device, rng)?;
            let tau_4d = tau_dev.reshape([b, 1, 1, 1])?;
            let keep = tau_4d.rsub_scalar(1.0)?;
            keep.mul(&ctx_f32)?.add(&tau_4d.mul(&eps_c)?)?
        } else {
            ctx_f32
        };

        // 4. Optional CFG action dropout (handles both single-action and L-step action history tensors).
        let action_in = apply_cfg_dropout(
            action,
            &model.config().action,
            b,
            model.config().context_len,
            cfg.cfg_drop_prob,
            device,
            rng,
        )?;

        // 5. Predict velocity (and optional reward/done heads + updated recurrent spatial memory).
        let pred =
            model.predict_velocity_with_memory(&x_t, &ctx_noisy, &t_dev, &tau_dev, &action_in, memory)?;
        let memory_out = pred.memory_out;

        // 6. Compute losses in F32 with autocast off for numerical stability under AMP (staying on device).
        let loss = with_autocast(false, || -> Result<FlowLossTensors> {
            let v_pred = if pred.velocity.dtype() == DType::F32 {
                pred.velocity
            } else {
                pred.velocity.to_dtype(DType::F32)?
            };
            let diff = v_pred.sub(&v_target)?;
            let need_x1_err = cfg.x1_loss_weighting || cfg.l1_loss_weight > 0.0 || cfg.edge_loss_weight > 0.0;
            let x1_err = if need_x1_err { Some(diff.mul(&one_minus_t)?) } else { None };
            let mut vel_loss = if cfg.x1_loss_weighting {
                x1_err.as_ref().expect("computed").square()?.mean_all()?
            } else {
                diff.square()?.mean_all()?
            };
            if cfg.l1_loss_weight > 0.0 {
                let charb_l1 = charbonnier_mean(x1_err.as_ref().expect("computed"))?;
                vel_loss = vel_loss.add(&charb_l1.mul_scalar(cfg.l1_loss_weight)?)?;
            }
            if cfg.edge_loss_weight > 0.0 && (h > 1 || w > 1) {
                let edge_loss = spatial_gradient_mse(x1_err.as_ref().expect("computed"), h, w)?;
                vel_loss = vel_loss.add(&edge_loss.mul_scalar(cfg.edge_loss_weight)?)?;
            }
            let mut total = vel_loss.clone();

            let mut rew_loss_opt = None;
            if let (Some(r_pred), Some(r_tgt)) = (pred.reward, reward_target)
                && cfg.reward_loss_weight > 0.0
            {
                let r_pred_f32 =
                    if r_pred.dtype() == DType::F32 { r_pred } else { r_pred.to_dtype(DType::F32)? };
                let r_tgt_f32 = if r_tgt.dtype() == DType::F32 {
                    r_tgt.reshape([b, 1])?
                } else {
                    r_tgt.to_dtype(DType::F32)?.reshape([b, 1])?
                };
                let r_tgt_sym = symlog(&r_tgt_f32)?;
                let r_sq = r_pred_f32.sub(&r_tgt_sym)?.square()?;
                let r_loss = if cfg.aux_low_t_weighting {
                    r_sq.mul(&one_minus_t.reshape([b, 1])?)?.mean_all()?
                } else {
                    r_sq.mean_all()?
                };
                total = total.add(&r_loss.mul_scalar(cfg.reward_loss_weight)?)?;
                rew_loss_opt = Some(r_loss);
            }

            let mut done_loss_opt = None;
            if let (Some(d_logits), Some(d_tgt)) = (pred.done_logits, done_target)
                && cfg.done_loss_weight > 0.0
            {
                let d_logits_f32 =
                    if d_logits.dtype() == DType::F32 { d_logits } else { d_logits.to_dtype(DType::F32)? };
                let log_probs = d_logits_f32.log_softmax(-1)?;
                let weighted_oh = build_binary_one_hot_weighted(d_tgt, b, cfg.done_pos_weight, device)?;
                let per_sample_ce = weighted_oh.mul(&log_probs)?.sum([1], false)?.neg()?;
                let ce = if cfg.aux_low_t_weighting {
                    per_sample_ce.mul(&one_minus_t.reshape([b])?)?.mean_all()?
                } else {
                    per_sample_ce.mean_all()?
                };
                total = total.add(&ce.mul_scalar(cfg.done_loss_weight)?)?;
                done_loss_opt = Some(ce);
            }

            Ok(FlowLossTensors { total, velocity: vel_loss, reward: rew_loss_opt, done: done_loss_opt })
        })?;
        Ok((loss, memory_out))
    }
}

/// Zero-anchored smooth Charbonnier / Pseudo-Huber L1 loss `mean(sqrt(err^2 + 1e-4) - 1e-2)`.
///
/// Quadratic below `|err| ~ 0.01` (~1.27 RGB levels, preventing background chatter) and linear above,
/// with exact `0.0` value at `err == 0`.
fn charbonnier_mean(err: &Tensor) -> Result<Tensor> {
    Ok(err.square()?.add_scalar(1e-4)?.sqrt()?.sub_scalar(1e-2)?.mean_all()?)
}

/// Edge-preserving spatial-gradient MSE loss on linear finite differences
/// `dx(x1_hat) - dx(x1) == dx(x1_err)` and `dy(x1_hat) - dy(x1) == dy(x1_err)`.
fn spatial_gradient_mse(x1_err: &Tensor, h: usize, w: usize) -> Result<Tensor> {
    let mut sum: Option<Tensor> = None;
    let mut count = 0.0f32;
    if w > 1 {
        let dx = x1_err.narrow(3, 1, w - 1)?.sub(&x1_err.narrow(3, 0, w - 1)?)?;
        let lx = dx.square()?.mean_all()?;
        sum = Some(lx);
        count += 1.0;
    }
    if h > 1 {
        let dy = x1_err.narrow(2, 1, h - 1)?.sub(&x1_err.narrow(2, 0, h - 1)?)?;
        let ly = dy.square()?.mean_all()?;
        sum = Some(match sum {
            Some(prev) => prev.add(&ly)?,
            None => ly,
        });
        count += 1.0;
    }
    let total = sum.expect("checked h > 1 || w > 1");
    Ok(if count > 1.0 { total.mul_scalar(1.0 / count)? } else { total })
}

fn to_device_f32(vals: &[f32], shape: impl Into<folo_core::Shape>, device: Device) -> Result<Tensor> {
    let t = Tensor::from_slice(vals, shape)?;
    Ok(if device.is_cpu() { t } else { t.to_device(device)? })
}

fn apply_cfg_dropout(
    action: &Tensor,
    cfg: &WorldActionConfig,
    batch: usize,
    context_len: usize,
    drop_prob: f32,
    device: Device,
    rng: &mut Rng,
) -> Result<Tensor> {
    if drop_prob <= 0.0 {
        return Ok(action.clone());
    }
    let mut dropped = vec![false; batch];
    let mut any = false;
    for flag in &mut dropped {
        if rng.next_f32() < drop_prob {
            *flag = true;
            any = true;
        }
    }
    if !any {
        return Ok(action.clone());
    }
    match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let cpu = action.to_device(Device::Cpu)?;
            let mut vals: Vec<u32> = match cpu.dtype() {
                DType::U32 => cpu.to_vec::<u32>()?,
                DType::I64 => cpu.to_vec::<i64>()?.into_iter().map(|v| v as u32).collect(),
                dt => {
                    return Err(WorldError::Invalid(format!("discrete action must be U32 or I64, got {dt}")));
                }
            };
            let null_idx = num_actions as u32;
            match action.dims() {
                [b] if *b == batch => {
                    for (v, &d) in vals.iter_mut().zip(&dropped) {
                        if d {
                            *v = null_idx;
                        }
                    }
                    let out = Tensor::from_vec(vals, [batch])?;
                    Ok(if device.is_cpu() { out } else { out.to_device(device)? })
                }
                [b, l] if *b == batch && (*l == context_len || *l == 1) => {
                    for (bi, &d) in dropped.iter().enumerate() {
                        if d {
                            for slot in 0..*l {
                                vals[bi * *l + slot] = null_idx;
                            }
                        }
                    }
                    let out = Tensor::from_vec(vals, [batch, *l])?;
                    Ok(if device.is_cpu() { out } else { out.to_device(device)? })
                }
                dims => Err(WorldError::Invalid(format!(
                    "discrete action shape {dims:?} incompatible with batch={batch}, context_len={context_len}"
                ))),
            }
        }
        WorldActionConfig::Continuous { dim } => {
            let keep: Vec<f32> = dropped.iter().map(|&d| if d { 0.0 } else { 1.0 }).collect();
            match action.dims() {
                [b, d] if *b == batch && *d == dim => {
                    let flag = to_device_f32(&keep, [batch, 1], device)?;
                    let flag =
                        if flag.dtype() == action.dtype() { flag } else { flag.to_dtype(action.dtype())? };
                    let masked = action.mul(&flag)?;
                    Ok(Tensor::cat(&[masked, flag], 1)?)
                }
                [b, d] if *b == batch && *d == dim + 1 => {
                    let mask = to_device_f32(&keep, [batch, 1], device)?;
                    let mask =
                        if mask.dtype() == action.dtype() { mask } else { mask.to_dtype(action.dtype())? };
                    Ok(action.mul(&mask)?)
                }
                [b, l, d] if *b == batch && *l == context_len && *d == dim => {
                    let flag = to_device_f32(&keep, [batch, 1, 1], device)?
                        .broadcast_to([batch, *l, 1])?
                        .contiguous()?;
                    let flag =
                        if flag.dtype() == action.dtype() { flag } else { flag.to_dtype(action.dtype())? };
                    let masked = action.mul(&flag)?;
                    Ok(Tensor::cat(&[masked, flag], 2)?)
                }
                [b, l, d] if *b == batch && *l == context_len && *d == dim + 1 => {
                    let mask = to_device_f32(&keep, [batch, 1, 1], device)?;
                    let mask =
                        if mask.dtype() == action.dtype() { mask } else { mask.to_dtype(action.dtype())? };
                    Ok(action.mul(&mask)?)
                }
                dims => Err(WorldError::Invalid(format!(
                    "continuous action shape {dims:?} != [{batch}, {dim}|{}] or [{batch}, {context_len}, {dim}|{}]",
                    dim + 1,
                    dim + 1
                ))),
            }
        }
    }
}

fn build_binary_one_hot_weighted(
    done_target: &Tensor,
    batch: usize,
    pos_weight: f32,
    device: Device,
) -> Result<Tensor> {
    let cpu = done_target.to_device(Device::Cpu)?;
    let flags: Vec<u8> = match cpu.dtype() {
        DType::U8 => cpu.to_vec::<u8>()?,
        DType::U32 => cpu.to_vec::<u32>()?.into_iter().map(|v| u8::from(v != 0)).collect(),
        DType::I64 => cpu.to_vec::<i64>()?.into_iter().map(|v| u8::from(v != 0)).collect(),
        dt => return Err(WorldError::Invalid(format!("done_target must be U8/U32/I64, got {dt}"))),
    };
    if flags.len() != batch {
        return Err(WorldError::Invalid(format!(
            "done_target length {} does not match batch size {batch}",
            flags.len()
        )));
    }
    let mut oh = vec![0.0f32; batch * 2];
    for (i, &f) in flags.iter().enumerate() {
        if f != 0 {
            oh[i * 2 + 1] = pos_weight;
        } else {
            oh[i * 2] = 1.0;
        }
    }
    to_device_f32(&oh, [batch, 2], device)
}
