//! Linear Rectified Flow training objective with logit-normal time sampling, context noise augmentation,
//! optional Rectified-Flow Self-Consistency / Shortcut distillation, optional Split-MeanFlow
//! algebraic interval-splitting consistency, optional classifier-free guidance (CFG) action dropout,
//! and auxiliary symlog reward & done losses.

mod config;
mod meanflow;
mod shortcut;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_autocast};

pub use config::FlowObjectiveConfig;
pub use meanflow::split_meanflow_target;
pub use shortcut::apply_context_noise;

use meanflow::compute_meanflow_predictions;
use shortcut::compute_shortcut_predictions;

use crate::config::WorldActionConfig;
use crate::error::{Result, WorldError};
use crate::model::{WorldModel, match_dtype, symlog};

/// Differentiable total loss plus scalar component breakdowns returned by [`FlowObjective::compute_loss`].
#[derive(Debug, Clone)]
pub struct FlowLoss {
    /// Scalar differentiable total loss
    /// (`velocity + w_sc * shortcut + w_mf * meanflow + w_r * reward + w_d * done`).
    pub total: Tensor,
    /// Mean rectified-flow loss (scalar `f32`, including optional weighted Charbonnier L1 and
    /// spatial-gradient edge MSE terms when non-zero).
    pub velocity: f32,
    /// Auxiliary symlog reward MSE (`0.0` when disabled or target absent).
    pub reward: f32,
    /// Auxiliary 2-class done cross-entropy (`0.0` when disabled or target absent).
    pub done: f32,
    /// Rectified-Flow Self-Consistency / Shortcut velocity MSE (`0.0` when disabled).
    pub shortcut: f32,
    /// Split-MeanFlow algebraic interval-splitting consistency MSE (`0.0` when disabled).
    pub meanflow: f32,
    /// Total weighted scalar loss value.
    pub total_value: f32,
}

/// On-device scalar loss tensors produced by
/// [`FlowObjective::compute_loss_tensors_with_memory_and_teacher`], allowing multi-step BPTT
/// unrolls to defer host readback until after the full unroll completes.
#[derive(Debug, Clone)]
pub(crate) struct FlowLossTensors {
    pub(crate) total: Tensor,
    pub(crate) velocity: Tensor,
    pub(crate) reward: Option<Tensor>,
    pub(crate) done: Option<Tensor>,
    pub(crate) shortcut: Option<Tensor>,
    pub(crate) meanflow: Option<Tensor>,
}

impl FlowLossTensors {
    /// Download `[velocity, reward, done, shortcut, meanflow, total]` in a single packed GPU->CPU
    /// transfer, avoiding extra GPU allocations when optional terms are absent.
    pub(crate) fn download_scalars(&self, device: Device) -> Result<[f32; 6]> {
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
            let mut parts = Vec::with_capacity(6);
            parts.push(vel);
            parts.push(rew);
            parts.push(done);
            if let Some(s) = &self.shortcut {
                parts.push(s.detach().reshape([1])?);
            }
            if let Some(m) = &self.meanflow {
                parts.push(m.detach().reshape([1])?);
            }
            parts.push(tot);
            let packed = Tensor::cat(&parts, 0)?;
            Ok(packed.to_device(Device::Cpu)?.to_vec::<f32>()?)
        })?;
        let mut idx = 3usize;
        let shortcut = if self.shortcut.is_some() {
            let v = vals[idx];
            idx += 1;
            v
        } else {
            0.0
        };
        let meanflow = if self.meanflow.is_some() {
            let v = vals[idx];
            idx += 1;
            v
        } else {
            0.0
        };
        Ok([vals[0], vals[1], vals[2], shortcut, meanflow, vals[idx]])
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
    /// - Velocity MSE + optional shortcut self-consistency MSE + optional symlog reward MSE +
    ///   optional 2-class done cross-entropy (`log_softmax`)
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
        self.compute_loss_with_memory_and_teacher(
            model,
            None,
            x1,
            context,
            action,
            reward_target,
            done_target,
            None,
            rng,
        )
        .map(|(loss, _)| loss)
    }

    /// Compute one Rectified Flow training loss batch using an optional detached `teacher` (typically
    /// the EMA shadow model) when `shortcut_consistency_weight > 0.0`; falls back to `model` under
    /// `no_grad()` when `teacher` is `None`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_loss_with_teacher<W: WorldModel + ?Sized>(
        &self,
        model: &W,
        teacher: Option<&W>,
        x1: &Tensor,
        context: &Tensor,
        action: &Tensor,
        reward_target: Option<&Tensor>,
        done_target: Option<&Tensor>,
        rng: &mut Rng,
    ) -> Result<FlowLoss> {
        self.compute_loss_with_memory_and_teacher(
            model,
            teacher,
            x1,
            context,
            action,
            reward_target,
            done_target,
            None,
            rng,
        )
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
        self.compute_loss_with_memory_and_teacher(
            model,
            None,
            x1,
            context,
            action,
            reward_target,
            done_target,
            memory,
            rng,
        )
    }

    /// Compute one Rectified Flow training loss batch with both optional recurrent spatial memory
    /// state `memory` and optional detached shortcut `teacher` (typically the EMA model).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_loss_with_memory_and_teacher<W: WorldModel + ?Sized>(
        &self,
        model: &W,
        teacher: Option<&W>,
        x1: &Tensor,
        context: &Tensor,
        action: &Tensor,
        reward_target: Option<&Tensor>,
        done_target: Option<&Tensor>,
        memory: Option<&Tensor>,
        rng: &mut Rng,
    ) -> Result<(FlowLoss, Option<Tensor>)> {
        let (tensors, memory_out) = self.compute_loss_tensors_with_memory_and_teacher(
            model,
            teacher,
            x1,
            context,
            action,
            reward_target,
            done_target,
            memory,
            rng,
        )?;
        let [velocity, reward, done, shortcut, meanflow, total_value] =
            tensors.download_scalars(x1.device())?;
        Ok((
            FlowLoss { total: tensors.total, velocity, reward, done, shortcut, meanflow, total_value },
            memory_out,
        ))
    }

    /// Compute one Rectified Flow loss step on-device (zero host readbacks) with an optional
    /// detached shortcut `teacher` so truncated BPTT can accumulate across steps before one final download.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_loss_tensors_with_memory_and_teacher<W: WorldModel + ?Sized>(
        &self,
        model: &W,
        teacher: Option<&W>,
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
        let x1_f32 = match_dtype(x1, DType::F32)?;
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
        let ctx_f32 = match_dtype(context, DType::F32)?;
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

        // 5b. Optional Rectified-Flow Self-Consistency / Shortcut distillation (all ops on-device,
        //     teacher 2-step target under `no_grad()`, student forward under caller's autocast).
        let shortcut_pair = if cfg.shortcut_consistency_weight > 0.0 {
            Some(compute_shortcut_predictions(
                model,
                teacher.unwrap_or(model),
                &x1_f32,
                &z0,
                &ctx_noisy,
                &tau_dev,
                &action_in,
                memory,
                b,
                cfg.shortcut_dt,
                cfg.shortcut_batch_fraction,
                device,
                rng,
            )?)
        } else {
            None
        };

        // 5c. Optional Split-MeanFlow algebraic interval-splitting consistency (zero JVP overhead,
        //     pure first-order autograd on device, teacher strictly under `no_grad()`).
        let meanflow_pair = if cfg.meanflow_weight > 0.0 {
            Some(compute_meanflow_predictions(
                model,
                teacher.unwrap_or(model),
                &x1_f32,
                &z0,
                &ctx_noisy,
                &tau_dev,
                &action_in,
                memory,
                b,
                cfg.meanflow_batch_fraction,
                cfg.meanflow_split_ratio,
                device,
                rng,
            )?)
        } else {
            None
        };

        // 6. Compute losses in F32 with autocast off for numerical stability under AMP (staying on device).
        let loss = with_autocast(false, || -> Result<FlowLossTensors> {
            let v_pred = match_dtype(&pred.velocity, DType::F32)?;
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

            let shortcut_opt = if let Some((v_pred_sc, v_target_sc)) = shortcut_pair {
                let v_pred_f32 = match_dtype(&v_pred_sc, DType::F32)?;
                let sc_loss = v_pred_f32.sub(&v_target_sc)?.square()?.mean_all()?;
                total = total.add(&sc_loss.mul_scalar(cfg.shortcut_consistency_weight)?)?;
                Some(sc_loss)
            } else {
                None
            };

            let meanflow_opt = if let Some((u_pred_mf, u_target_mf)) = meanflow_pair {
                let u_pred_f32 = match_dtype(&u_pred_mf, DType::F32)?;
                let mf_loss = u_pred_f32.sub(&u_target_mf)?.square()?.mean_all()?;
                total = total.add(&mf_loss.mul_scalar(cfg.meanflow_weight)?)?;
                Some(mf_loss)
            } else {
                None
            };

            let mut rew_loss_opt = None;
            if let (Some(r_pred), Some(r_tgt)) = (pred.reward, reward_target)
                && cfg.reward_loss_weight > 0.0
            {
                let r_pred_f32 = match_dtype(&r_pred, DType::F32)?;
                let r_tgt_f32 = match_dtype(r_tgt, DType::F32)?.reshape([b, 1])?;
                let r_sq = r_pred_f32.sub(&symlog(&r_tgt_f32)?)?.square()?;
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
                let log_probs = match_dtype(&d_logits, DType::F32)?.log_softmax(-1)?;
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

            Ok(FlowLossTensors {
                total,
                velocity: vel_loss,
                reward: rew_loss_opt,
                done: done_loss_opt,
                shortcut: shortcut_opt,
                meanflow: meanflow_opt,
            })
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
            if !matches!(action.dtype(), DType::U32 | DType::I64) {
                return Err(WorldError::Invalid(format!(
                    "discrete action must be U32 or I64, got {}",
                    action.dtype()
                )));
            }
            let drop_u32: Vec<u32> = dropped.iter().map(|&d| u32::from(d)).collect();
            let drop_idx = match action.dims() {
                [b] if *b == batch => {
                    let t = Tensor::from_vec(drop_u32, [1, batch])?;
                    if device.is_cpu() { t } else { t.to_device(device)? }
                }
                [b, l] if *b == batch && (*l == context_len || *l == 1) => {
                    let t = Tensor::from_vec(drop_u32, [1, batch, 1])?;
                    let t = if device.is_cpu() { t } else { t.to_device(device)? };
                    t.broadcast_to([1, batch, *l])?
                }
                dims => {
                    return Err(WorldError::Invalid(format!(
                        "discrete action shape {dims:?} incompatible with batch={batch}, context_len={context_len}"
                    )));
                }
            };
            let action_dev =
                if action.device() == device { action.clone() } else { action.to_device(device)? };
            let null_act = Tensor::full_with(action.dims(), num_actions as f64, action.dtype(), device)?;
            let stacked = Tensor::stack(&[action_dev, null_act], 0)?;
            Ok(stacked.gather(0, &drop_idx)?.squeeze(0)?)
        }
        WorldActionConfig::Continuous { dim } => {
            let keep: Vec<f32> = dropped.iter().map(|&d| if d { 0.0 } else { 1.0 }).collect();
            let (is_seq, needs_flag) = match action.dims() {
                [b, d] if *b == batch && (*d == dim || *d == dim + 1) => (false, *d == dim),
                [b, l, d] if *b == batch && *l == context_len && (*d == dim || *d == dim + 1) => {
                    (true, *d == dim)
                }
                dims => {
                    return Err(WorldError::Invalid(format!(
                        "continuous action shape {dims:?} != [{batch}, {dim}|{}] or [{batch}, {context_len}, {dim}|{}]",
                        dim + 1,
                        dim + 1
                    )));
                }
            };
            let mask = if is_seq {
                let m = to_device_f32(&keep, [batch, 1, 1], device)?;
                if needs_flag { m.broadcast_to([batch, context_len, 1])?.contiguous()? } else { m }
            } else {
                to_device_f32(&keep, [batch, 1], device)?
            };
            let mask = match_dtype(&mask, action.dtype())?;
            let masked = action.mul(&mask)?;
            if needs_flag {
                Ok(Tensor::cat(&[masked, mask], if is_seq { 2 } else { 1 })?)
            } else {
                Ok(masked)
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
    if !matches!(done_target.dtype(), DType::U8 | DType::U32 | DType::I64) {
        return Err(WorldError::Invalid(format!(
            "done_target must be U8/U32/I64, got {}",
            done_target.dtype()
        )));
    }
    if done_target.numel() != batch {
        return Err(WorldError::Invalid(format!(
            "done_target length {} does not match batch size {batch}",
            done_target.numel()
        )));
    }
    let on_dev =
        if done_target.device() == device { done_target.clone() } else { done_target.to_device(device)? };
    let flat = on_dev.contiguous()?.reshape([batch, 1])?.to_dtype(DType::F32)?;
    let zero = Tensor::zeros_with([1, 1], DType::F32, device)?;
    let is_done = flat.ne(&zero)?;
    let col0 = is_done.rsub_scalar(1.0)?;
    let col1 = if pos_weight == 1.0 { is_done } else { is_done.mul_scalar(pos_weight)? };
    Ok(Tensor::cat(&[col0, col1], 1)?)
}
