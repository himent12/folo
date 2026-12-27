//! Linear Rectified Flow training objective with logit-normal time sampling, context noise augmentation,
//! optional Rectified-Flow Self-Consistency / Shortcut distillation, optional Split-MeanFlow
//! algebraic interval-splitting consistency, optional classifier-free guidance (CFG) action dropout,
//! and auxiliary symlog reward & done losses.

mod config;
mod meanflow;
mod shortcut;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};

pub use config::FlowObjectiveConfig;
pub use meanflow::split_meanflow_target;
pub use shortcut::apply_context_noise;

use meanflow::compute_meanflow_predictions;
use shortcut::compute_shortcut_predictions;

use crate::codec::to_device_if_needed;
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
    pub(crate) fn download_scalars(&self, _device: Device) -> Result<[f32; 6]> {
        crate::codec::download_packed_scalars([
            Some(&self.velocity),
            self.reward.as_ref(),
            self.done.as_ref(),
            self.shortcut.as_ref(),
            self.meanflow.as_ref(),
            Some(&self.total),
        ])
    }
}

/// Borrow the noisy context, target and conditioning inputs for consistency training.
pub(super) struct ConsistencyInputs<'a> {
    pub x1_f32: &'a Tensor,
    pub z0: &'a Tensor,
    pub ctx_noisy: &'a Tensor,
    pub tau_dev: &'a Tensor,
    pub action_in: &'a Tensor,
    pub memory: Option<&'a Tensor>,
    pub batch: usize,
    pub device: Device,
}

/// Inputs for the selected batch prefix, with detached memory for the teacher.
pub(super) struct ConsistencySlice {
    pub k: usize,
    pub x1: Tensor,
    pub z0: Tensor,
    pub ctx: Tensor,
    pub tau: Tensor,
    pub act: Tensor,
    pub mem_det: Option<Tensor>,
    pub mem: Option<Tensor>,
}

impl ConsistencySlice {
    /// Select the requested fraction of the batch, rounded up to at least one example.
    pub(super) fn slice(inputs: &ConsistencyInputs<'_>, batch_fraction: f32) -> Result<Self> {
        let batch = inputs.batch;
        let k = ((batch as f64) * (batch_fraction as f64)).ceil().clamp(1.0, batch as f64) as usize;
        let slice_b = |t: &Tensor| -> Result<Tensor> {
            if k == batch { Ok(t.clone()) } else { Ok(t.narrow(0, 0, k)?.contiguous()?) }
        };
        let mem_det = inputs.memory.map(|m| slice_b(&m.detach())).transpose()?;
        let mem = inputs.memory.map(slice_b).transpose()?;
        Ok(Self {
            k,
            x1: slice_b(inputs.x1_f32)?,
            z0: slice_b(inputs.z0)?,
            ctx: slice_b(inputs.ctx_noisy)?,
            tau: slice_b(inputs.tau_dev)?,
            act: slice_b(inputs.action_in)?,
            mem_det,
            mem,
        })
    }

    /// Compute a two-step teacher target without gradients and a one-step student prediction.
    pub(super) fn eval_two_step<W: WorldModel + ?Sized>(
        &self,
        student: &W,
        teacher: &W,
        x_start: &Tensor,
        t_start: &Tensor,
        step_mid: impl FnOnce(&Tensor) -> Result<(Tensor, Tensor)>,
        combine: impl FnOnce(&Tensor, &Tensor) -> Result<Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let target = {
            let _ng = no_grad();
            let out1 = teacher.predict_velocity_with_memory(
                x_start,
                &self.ctx,
                t_start,
                &self.tau,
                &self.act,
                self.mem_det.as_ref(),
            )?;
            let v1_f32 = with_autocast(false, || match_dtype(&out1.velocity, DType::F32))?;
            let (x_mid, t_mid) = with_autocast(false, || step_mid(&v1_f32))?;
            let out2 = teacher.predict_velocity_with_memory(
                &x_mid,
                &self.ctx,
                &t_mid,
                &self.tau,
                &self.act,
                self.mem_det.as_ref(),
            )?;
            combine(&v1_f32, &out2.velocity)?
        };
        let pred = student.predict_velocity_with_memory(
            x_start,
            &self.ctx,
            t_start,
            &self.tau,
            &self.act,
            self.mem.as_ref(),
        )?;
        Ok((pred.velocity, target))
    }
}

/// Sample logit-normal flow times with an optional point mass at zero.
/// Draw the full normal vector before the optional Bernoulli draws for deterministic resume.
#[doc(hidden)]
pub fn sample_flow_times(batch: usize, mean: f32, std: f32, zero_prob: f32, rng: &mut Rng) -> Vec<f32> {
    let mut times = vec![0.0; batch];
    rng.fill_normal(&mut times, mean, std);
    for t in &mut times {
        *t = if zero_prob > 0.0 && rng.next_f32() < zero_prob {
            0.0
        } else {
            (1.0 / (1.0 + (-*t).exp())).clamp(1e-4, 0.95)
        };
    }
    times
}

/// Sample per-example noise levels. A selected row consumes noise even if its draw rounds to zero.
#[doc(hidden)]
pub fn sample_context_levels(batch: usize, probability: f32, cap: f32, rng: &mut Rng) -> (Vec<f32>, bool) {
    let mut levels = vec![0.0; batch];
    let mut selected = false;
    if probability > 0.0 && cap > 0.0 {
        for level in &mut levels {
            if rng.next_f32() < probability {
                *level = rng.uniform(0.0, cap);
                selected = true;
            }
        }
    }
    (levels, selected)
}

/// Mix an F32 context with Gaussian noise using one level per batch row.
#[doc(hidden)]
pub fn mix_context_noise(
    context: Tensor,
    levels: &Tensor,
    selected: bool,
    rng: &mut Rng,
) -> folo_core::Result<Tensor> {
    if !selected {
        return Ok(context);
    }
    let noise = Tensor::randn_on(context.dims(), 0.0, 1.0, DType::F32, levels.device(), rng)?;
    let tau = levels.reshape([levels.numel(), 1, 1, 1])?;
    tau.rsub_scalar(1.0)?.mul(&context)?.add(&tau.mul(&noise)?)
}

/// Interpolate initial noise and clean targets at the sampled per-example times.
pub(super) fn lerp_x_t(z0: &Tensor, x1: &Tensor, t: &Tensor, batch: usize) -> Result<(Tensor, Tensor)> {
    let t_4d = t.reshape([batch, 1, 1, 1])?;
    let one_minus_t = t_4d.rsub_scalar(1.0)?;
    let x_t = one_minus_t.mul(z0)?.add(&t_4d.mul(x1)?)?;
    Ok((x_t, one_minus_t))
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
        invalid_if!(c != expected_c, "FlowObjective: x1 must have {expected_c} channels, got {c}");
        let device = x1.device();
        let cfg = &self.config;
        let tau_cap = cfg.max_context_noise.min(model.config().max_context_noise);

        // 1. Logit-normal flow time t = sigmoid(u), u ~ N(mu, sigma^2), with optional exact t = 0.0
        //    boundary sampling so 1-step and step-0 of few-step Euler rollouts are densely supervised.
        let t_vals = sample_flow_times(b, cfg.logit_normal_mean, cfg.logit_normal_std, cfg.t_zero_prob, rng);
        let t_dev = to_device_if_needed(Tensor::from_vec(t_vals, [b])?, device)?;

        // 2. Linear interpolant x_t = (1 - t) * z0 + t * x1, target velocity v* = x1 - z0.
        let x1_f32 = match_dtype(x1, DType::F32)?;
        let z0 = Tensor::randn_on([b, c, h, w], 0.0, 1.0, DType::F32, device, rng)?;
        let (x_t, one_minus_t) = lerp_x_t(&z0, &x1_f32, &t_dev, b)?;
        let v_target = x1_f32.sub(&z0)?;

        // 3. Context noise augmentation: tau ~ U(0, tau_cap) with prob context_noise_prob.
        let (tau_vals, any_noise) = sample_context_levels(b, cfg.context_noise_prob, tau_cap, rng);
        let tau_dev = to_device_if_needed(Tensor::from_vec(tau_vals, [b])?, device)?;
        let ctx_f32 = match_dtype(context, DType::F32)?;
        let ctx_noisy = mix_context_noise(ctx_f32, &tau_dev, any_noise, rng)?;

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

        let consistency_in = ConsistencyInputs {
            x1_f32: &x1_f32,
            z0: &z0,
            ctx_noisy: &ctx_noisy,
            tau_dev: &tau_dev,
            action_in: &action_in,
            memory,
            batch: b,
            device,
        };
        let teacher_ref = teacher.unwrap_or(model);
        let shortcut_pair = (cfg.shortcut_consistency_weight > 0.0)
            .then(|| {
                compute_shortcut_predictions(
                    model,
                    teacher_ref,
                    &consistency_in,
                    cfg.shortcut_dt,
                    cfg.shortcut_batch_fraction,
                    rng,
                )
            })
            .transpose()?;
        let meanflow_pair = (cfg.meanflow_weight > 0.0)
            .then(|| {
                compute_meanflow_predictions(
                    model,
                    teacher_ref,
                    &consistency_in,
                    cfg.meanflow_batch_fraction,
                    cfg.meanflow_split_ratio,
                    rng,
                )
            })
            .transpose()?;

        // 6. Compute losses in F32 with autocast off for numerical stability under AMP (staying on device).
        let loss = with_autocast(false, || -> Result<FlowLossTensors> {
            let v_pred = match_dtype(&pred.velocity, DType::F32)?;
            let diff = v_pred.sub(&v_target)?;
            let need_x1_err = cfg.x1_loss_weighting || cfg.l1_loss_weight > 0.0 || cfg.edge_loss_weight > 0.0;
            let x1_err = need_x1_err.then(|| diff.mul(&one_minus_t)).transpose()?;
            let mut vel_loss = if cfg.x1_loss_weighting {
                x1_err.as_ref().expect("computed").square()?.mean_all()?
            } else {
                diff.square()?.mean_all()?
            };
            if cfg.l1_loss_weight > 0.0 {
                let charb_l1 = charbonnier_mean(x1_err.as_ref().expect("computed"), 1e-2, 1e-4)?;
                vel_loss = vel_loss.add(&charb_l1.mul_scalar(cfg.l1_loss_weight)?)?;
            }
            if cfg.edge_loss_weight > 0.0 && (h > 1 || w > 1) {
                let edge_loss = spatial_gradient_mse(x1_err.as_ref().expect("computed"), h, w)?;
                vel_loss = vel_loss.add(&edge_loss.mul_scalar(cfg.edge_loss_weight)?)?;
            }
            let mut total = vel_loss.clone();

            let shortcut_opt =
                add_consistency_mse(&mut total, shortcut_pair, cfg.shortcut_consistency_weight)?;
            let meanflow_opt = add_consistency_mse(&mut total, meanflow_pair, cfg.meanflow_weight)?;

            let mut rew_loss_opt = None;
            if let (Some(r_pred), Some(r_tgt)) = (pred.reward, reward_target)
                && cfg.reward_loss_weight > 0.0
            {
                let r_pred_f32 = match_dtype(&r_pred, DType::F32)?;
                let r_tgt_f32 = match_dtype(r_tgt, DType::F32)?.reshape([b, 1])?;
                let r_sq = r_pred_f32.sub(&symlog(&r_tgt_f32)?)?.square()?;
                let r_loss = reduce_aux_loss(r_sq, cfg.aux_low_t_weighting, &one_minus_t.reshape([b, 1])?)?;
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
                let ce = reduce_aux_loss(per_sample_ce, cfg.aux_low_t_weighting, &one_minus_t.reshape([b])?)?;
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

fn add_consistency_mse(
    total: &mut Tensor,
    pair: Option<(Tensor, Tensor)>,
    weight: f32,
) -> Result<Option<Tensor>> {
    let Some((pred, target)) = pair else { return Ok(None) };
    let loss = match_dtype(&pred, DType::F32)?.sub(&target)?.square()?.mean_all()?;
    *total = total.add(&loss.mul_scalar(weight)?)?;
    Ok(Some(loss))
}

fn reduce_aux_loss(per_sample: Tensor, low_t_weighting: bool, weight: &Tensor) -> Result<Tensor> {
    Ok(if low_t_weighting { per_sample.mul(weight)?.mean_all()? } else { per_sample.mean_all()? })
}

/// Zero-anchored smooth Charbonnier / Pseudo-Huber L1 loss `mean(sqrt(sq + eps^2) - eps)`.
pub(crate) fn charbonnier_mean_from_sq(sq: &Tensor, eps: f32, eps_sq: f32) -> Result<Tensor> {
    Ok(sq.add_scalar(eps_sq)?.sqrt()?.sub_scalar(eps)?.mean_all()?)
}

/// Zero-anchored smooth Charbonnier L1 loss over raw error `err`.
pub(crate) fn charbonnier_mean(err: &Tensor, eps: f32, eps_sq: f32) -> Result<Tensor> {
    charbonnier_mean_from_sq(&err.square()?, eps, eps_sq)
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
    let dropped: Vec<bool> = (0..batch).map(|_| rng.next_f32() < drop_prob).collect();
    if !dropped.iter().any(|&d| d) {
        return Ok(action.clone());
    }
    mask_cfg_actions(action, cfg, context_len, &dropped, device)
}

/// Apply a per-example classifier-free guidance mask to an action or its complete history.
#[doc(hidden)]
pub fn mask_cfg_actions(
    action: &Tensor,
    cfg: &WorldActionConfig,
    context_len: usize,
    dropped: &[bool],
    device: Device,
) -> Result<Tensor> {
    let batch = dropped.len();
    match *cfg {
        WorldActionConfig::Discrete { num_actions } => {
            invalid_if!(
                !matches!(action.dtype(), DType::U32 | DType::I64),
                "discrete action must be U32 or I64, got {}",
                action.dtype()
            );
            let drop_u32: Vec<u32> = dropped.iter().map(|&d| u32::from(d)).collect();
            let drop_idx = match action.dims() {
                [b] if *b == batch => to_device_if_needed(Tensor::from_vec(drop_u32, [1, batch])?, device)?,
                [b, l] if *b == batch && (*l == context_len || *l == 1) => {
                    to_device_if_needed(Tensor::from_vec(drop_u32, [1, batch, 1])?, device)?
                        .broadcast_to([1, batch, *l])?
                }
                dims => {
                    return Err(WorldError::Invalid(format!(
                        "discrete action shape {dims:?} incompatible with batch={batch}, context_len={context_len}"
                    )));
                }
            };
            let action_dev = to_device_if_needed(action.clone(), device)?;
            let null_act = Tensor::full_with(action.dims(), num_actions as f64, action.dtype(), device)?;
            Ok(Tensor::stack(&[action_dev, null_act], 0)?.gather(0, &drop_idx)?.squeeze(0)?)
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
                let m = to_device_if_needed(Tensor::from_vec(keep, [batch, 1, 1])?, device)?;
                if needs_flag { m.broadcast_to([batch, context_len, 1])?.contiguous()? } else { m }
            } else {
                to_device_if_needed(Tensor::from_vec(keep, [batch, 1])?, device)?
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

/// Build weighted two-class termination targets from integer done flags.
#[doc(hidden)]
pub fn build_binary_one_hot_weighted(
    done_target: &Tensor,
    batch: usize,
    pos_weight: f32,
    device: Device,
) -> Result<Tensor> {
    invalid_if!(
        !matches!(done_target.dtype(), DType::U8 | DType::U32 | DType::I64),
        "done_target must be U8/U32/I64, got {}",
        done_target.dtype()
    );
    invalid_if!(
        done_target.numel() != batch,
        "done_target length {} does not match batch size {batch}",
        done_target.numel()
    );
    let flat = to_device_if_needed(done_target.clone(), device)?
        .contiguous()?
        .reshape([batch, 1])?
        .to_dtype(DType::F32)?;
    let is_done = flat.ne(&Tensor::zeros_with([1, 1], DType::F32, device)?)?;
    let col0 = is_done.rsub_scalar(1.0)?;
    let col1 = if pos_weight == 1.0 { is_done } else { is_done.mul_scalar(pos_weight)? };
    Ok(Tensor::cat(&[col0, col1], 1)?)
}
