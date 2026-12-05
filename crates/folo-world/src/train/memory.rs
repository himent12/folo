//! Multi-step truncated BPTT unrolling and `SequenceBatch` unpacking helpers for [`super::WorldTrainer`].

use folo_api::WorldLoss;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::SequenceBatch;

use crate::config::{WorldActionConfig, WorldModelConfig};
use crate::error::{Result, WorldError};
use crate::flow::{FlowLossTensors, FlowObjective};
use crate::model::WorldModel;

pub(super) type UnpackedStep = (Tensor, Tensor, Tensor, Option<Tensor>, Option<Tensor>);

/// Per-microbatch options for [`compute_bptt_microbatch`].
#[derive(Debug, Clone, Copy)]
pub(super) struct BpttOptions {
    /// Number of consecutive rollout steps unrolled (`>= 1`).
    pub bptt_steps: usize,
    /// Whether the batch carries reward supervision targets.
    pub has_rewards: bool,
    /// Whether the batch carries termination (`done`) supervision targets.
    pub has_dones: bool,
    /// Effective per-lane Self-Forcing probability (`0.0` disables Self-Forcing with zero extra forwards).
    pub self_forcing_prob: f32,
    /// Target compute device.
    pub device: Device,
}

/// Unpack a single step `step_offset` (`0..bptt_steps`) from a collated [`SequenceBatch`] into
/// `(x1, context, action, reward, done)` tensors placed on `device`.
pub(super) fn unpack_batch_step(
    batch: &SequenceBatch,
    step_offset: usize,
    cfg: &WorldModelConfig,
    has_rewards: bool,
    has_dones: bool,
    device: Device,
) -> Result<UnpackedStep> {
    let [b, t, c, h, w] = batch.shape;
    let l = cfg.context_len;
    let c_z = cfg.latent_channels;
    if c != c_z || t < l + step_offset + 1 {
        return Err(WorldError::Invalid(format!(
            "SequenceBatch shape {:?} incompatible with latent_channels={c_z}, context_len={l}, step_offset={step_offset}",
            batch.shape
        )));
    }
    if batch.frames.is_empty() {
        return Err(WorldError::Invalid("WorldTrainer requires float frames (`u8_frames = false`)".into()));
    }

    let frame_elems = c_z * h * w;
    let ctx_elems = l * frame_elems;
    let mut ctx_buf = Vec::with_capacity(b * ctx_elems);
    let mut x1_buf = Vec::with_capacity(b * frame_elems);
    let steps = t - 1;
    let act_step = step_offset + l - 1;

    for bi in 0..b {
        let base = bi * t * frame_elems + step_offset * frame_elems;
        ctx_buf.extend_from_slice(&batch.frames[base..base + ctx_elems]);
        let x1_off = base + ctx_elems;
        x1_buf.extend_from_slice(&batch.frames[x1_off..x1_off + frame_elems]);
    }

    let mut ctx = Tensor::from_vec(ctx_buf, [b, c_z * l, h, w])?;
    let mut x1 = Tensor::from_vec(x1_buf, [b, c_z, h, w])?;
    let mut act = match cfg.action {
        WorldActionConfig::Discrete { num_actions } => {
            let null_idx = num_actions as u32;
            let mut a = Vec::with_capacity(b * l);
            for bi in 0..b {
                for slot in 0..l {
                    let t_step = step_offset + slot;
                    let idx = bi * steps + t_step;
                    let valid = t_step == act_step || batch.step_mask.get(idx).copied().unwrap_or(1) != 0;
                    a.push(if valid { batch.actions_discrete[idx] } else { null_idx });
                }
            }
            Tensor::from_vec(a, [b, l])?
        }
        WorldActionConfig::Continuous { dim } => {
            let mut a = Vec::with_capacity(b * l * (dim + 1));
            for bi in 0..b {
                for slot in 0..l {
                    let t_step = step_offset + slot;
                    let idx = bi * steps + t_step;
                    let valid = t_step == act_step || batch.step_mask.get(idx).copied().unwrap_or(1) != 0;
                    if valid {
                        let off = idx * dim;
                        a.extend_from_slice(&batch.actions_continuous[off..off + dim]);
                        a.push(1.0);
                    } else {
                        a.extend(std::iter::repeat_n(0.0f32, dim + 1));
                    }
                }
            }
            Tensor::from_vec(a, [b, l, dim + 1])?
        }
    };

    let mut rew = if cfg.predict_reward_done && has_rewards {
        let mut r = Vec::with_capacity(b);
        for bi in 0..b {
            r.push(batch.rewards[bi * steps + act_step]);
        }
        Some(Tensor::from_vec(r, [b])?)
    } else {
        None
    };
    let mut done = if cfg.predict_reward_done && has_dones {
        let mut d = Vec::with_capacity(b);
        for bi in 0..b {
            d.push(u8::from(batch.dones[bi * steps + act_step] == 1));
        }
        Some(Tensor::from_vec(d, [b])?)
    } else {
        None
    };

    if !device.is_cpu() {
        ctx = ctx.to_device(device)?;
        x1 = x1.to_device(device)?;
        act = act.to_device(device)?;
        rew = rew.map(|t| t.to_device(device)).transpose()?;
        done = done.map(|t| t.to_device(device)).transpose()?;
    }
    Ok((x1, ctx, act, rew, done))
}

/// Unroll `opts.bptt_steps` consecutive steps over `batch`, threading `SpatialMemoryCell`'s recurrent
/// hidden state `h_0 -> h_1 -> ... -> h_{K-1}` through autograd and averaging the differentiable
/// loss across all unroll steps.
///
/// Episode boundaries (`batch.dones[bi * steps + act_step] != 0`, covering both `Terminated` and
/// `Truncated`) zero the recurrent state and cut BPTT gradients on the corresponding batch lanes
/// before the next unroll step. When `opts.self_forcing_prob > 0.0`, each unroll step `k > 0`
/// probabilistically replaces slot `L - 1` of eligible non-boundary, unpadded lanes with a detached
/// (`no_grad`) 1-step `t = 0` prediction from step `k - 1` (clamped to `[-1, 1]` in pixel space,
/// unclamped when `model_cfg.latent_space == true`), while keeping differentiable recurrent memory
/// state `h_k` threaded cleanly through BPTT autograd. All scalar loss components accumulate
/// on-device across the unroll and are downloaded in a single packed GPU->CPU transfer before
/// returning.
pub(super) fn compute_bptt_microbatch<W: WorldModel + ?Sized>(
    objective: &FlowObjective,
    model: &W,
    batch: &SequenceBatch,
    model_cfg: &WorldModelConfig,
    opts: BpttOptions,
    flow_rng: &mut Rng,
) -> Result<(Option<Tensor>, WorldLoss, bool)> {
    let bptt_steps = opts.bptt_steps;
    let device = opts.device;
    let [b, t, _, _, _] = batch.shape;
    let need_t = model_cfg.context_len + bptt_steps;
    if t < need_t {
        return Err(WorldError::Invalid(format!(
            "SequenceBatch temporal length {t} is smaller than context_len ({}) + bptt_steps ({bptt_steps}) = {need_t}",
            model_cfg.context_len
        )));
    }

    let steps = t - 1;
    let sf_active = opts.self_forcing_prob > 0.0;
    let mut h: Option<Tensor> = None;
    let mut prev_step: Option<(Tensor, Tensor, Option<Tensor>)> = None;
    let mut total_tensor: Option<Tensor> = None;
    let mut sum_vel: Option<Tensor> = None;
    let mut sum_rew: Option<Tensor> = None;
    let mut sum_done: Option<Tensor> = None;

    for k in 0..bptt_steps {
        let (x1, mut ctx, act, rew, done) =
            unpack_batch_step(batch, k, model_cfg, opts.has_rewards, opts.has_dones, device)?;

        if let Some((prev_ctx, prev_act, prev_h_in)) = prev_step.take() {
            let prev_act_step = (k - 1) + model_cfg.context_len - 1;
            let (sf_mask, any_selected) =
                sample_bptt_sf_mask(batch, b, steps, prev_act_step, opts.self_forcing_prob, flow_rng);
            if any_selected {
                ctx = apply_bptt_self_forcing(
                    model,
                    &ctx,
                    &prev_ctx,
                    &prev_act,
                    prev_h_in.as_ref(),
                    &sf_mask,
                    flow_rng,
                )?;
            }
        }

        let h_in_detached =
            if sf_active && k + 1 < bptt_steps { h.as_ref().map(Tensor::detach) } else { None };
        let (fl, h_next) = objective.compute_loss_tensors_with_memory(
            model,
            &x1,
            &ctx,
            &act,
            rew.as_ref(),
            done.as_ref(),
            h.as_ref(),
            flow_rng,
        )?;

        if sf_active && k + 1 < bptt_steps {
            prev_step = Some((ctx, act, h_in_detached));
        }

        // Reset hidden state and sever BPTT gradients on any lane that ended an episode at step `k`.
        h = if k + 1 < bptt_steps {
            match h_next {
                Some(h_cur) => {
                    Some(mask_done_lanes(h_cur, batch, b, steps, k + model_cfg.context_len - 1, device)?)
                }
                None => None,
            }
        } else {
            h_next
        };

        with_autocast(false, || -> Result<()> {
            let vel_d = fl.velocity.detach();
            sum_vel = Some(match sum_vel.take() {
                Some(prev) => prev.add(&vel_d)?,
                None => vel_d,
            });
            if let Some(r) = fl.reward {
                let r_d = r.detach();
                sum_rew = Some(match sum_rew.take() {
                    Some(prev) => prev.add(&r_d)?,
                    None => r_d,
                });
            }
            if let Some(d) = fl.done {
                let d_d = d.detach();
                sum_done = Some(match sum_done.take() {
                    Some(prev) => prev.add(&d_d)?,
                    None => d_d,
                });
            }
            total_tensor = Some(match total_tensor.take() {
                Some(prev) => prev.add(&fl.total)?,
                None => fl.total,
            });
            Ok(())
        })?;
    }

    let inv_k = 1.0f32 / (bptt_steps as f32);
    let (avg_tensor, packed) = with_autocast(false, || -> Result<(Tensor, FlowLossTensors)> {
        let tot = total_tensor.expect("bptt_steps >= 1");
        let vel = sum_vel.expect("bptt_steps >= 1");
        let avg_tot = if bptt_steps > 1 { tot.mul_scalar(inv_k)? } else { tot };
        let avg_vel = if bptt_steps > 1 { vel.mul_scalar(inv_k)? } else { vel };
        let avg_rew = match sum_rew {
            Some(r) if bptt_steps > 1 => Some(r.mul_scalar(inv_k)?),
            other => other,
        };
        let avg_done = match sum_done {
            Some(d) if bptt_steps > 1 => Some(d.mul_scalar(inv_k)?),
            other => other,
        };
        let packed =
            FlowLossTensors { total: avg_tot.clone(), velocity: avg_vel, reward: avg_rew, done: avg_done };
        Ok((avg_tot, packed))
    })?;

    let [flow, reward, done, total] = packed.download_scalars(device)?;
    let loss = WorldLoss { flow, reward, done, total };
    if !total.is_finite() {
        return Ok((None, loss, false));
    }
    Ok((Some(avg_tensor), loss, true))
}

fn sample_bptt_sf_mask(
    batch: &SequenceBatch,
    b: usize,
    steps: usize,
    prev_act_step: usize,
    self_forcing_prob: f32,
    rng: &mut Rng,
) -> (Vec<f32>, bool) {
    let has_step_mask = batch.step_mask.len() >= b * steps;
    let has_dones = batch.dones.len() >= b * steps;
    let mut mask = Vec::with_capacity(b);
    let mut any_selected = false;
    for bi in 0..b {
        let prev_idx = bi * steps + prev_act_step;
        let step_ok = !has_step_mask || batch.step_mask[prev_idx] != 0;
        let not_done = !has_dones || batch.dones[prev_idx] == 0;
        let selected =
            step_ok && not_done && (self_forcing_prob >= 1.0 || rng.next_f32() < self_forcing_prob);
        if selected {
            mask.push(1.0f32);
            any_selected = true;
        } else {
            mask.push(0.0f32);
        }
    }
    (mask, any_selected)
}

/// Generate a detached (`no_grad`) 1-step `t = 0` prediction `x1_hat` from step `k - 1`'s
/// `(prev_ctx, prev_act, prev_h_in)` and substitute slot `L - 1` of step `k`'s `gt_ctx` on the
/// selected eligible lanes (`lane_mask[bi] == 1.0`).
///
/// Pixel-space predictions (`!model.config().latent_space`) are clamped to `[-1, 1]`; latent-space
/// Gaussian latents (`model.config().latent_space == true`) remain unclamped.
fn apply_bptt_self_forcing<W: WorldModel + ?Sized>(
    model: &W,
    gt_ctx: &Tensor,
    prev_ctx: &Tensor,
    prev_act: &Tensor,
    prev_h_in: Option<&Tensor>,
    lane_mask: &[f32],
    rng: &mut Rng,
) -> Result<Tensor> {
    let (b, cc, h, w) = gt_ctx.dims4()?;
    let cfg = model.config();
    let l = cfg.context_len;
    let c_z = cfg.latent_channels;
    debug_assert_eq!(cc, c_z * l);
    debug_assert_eq!(lane_mask.len(), b);
    let device = gt_ctx.device();

    let _ng = no_grad();
    let t_zero = Tensor::zeros_with([b], DType::F32, device)?;
    let tau_zero = Tensor::zeros_with([b], DType::F32, device)?;
    let z0 = Tensor::randn_on([b, c_z, h, w], 0.0, 1.0, DType::F32, device, rng)?;
    let pred = model.predict_velocity_with_memory(&z0, prev_ctx, &t_zero, &tau_zero, prev_act, prev_h_in)?;

    with_autocast(false, || -> Result<Tensor> {
        let v_f32 = if pred.velocity.dtype() == DType::F32 {
            pred.velocity
        } else {
            pred.velocity.to_dtype(DType::F32)?
        };
        // At t = 0, 1-step Euler integrates x1_hat = z0 + 1.0 * v_theta(z0, prev_ctx, 0, 0, prev_act, prev_h_in).
        // Latent-space Gaussian latents must remain unclamped; only pixel-space frames live in [-1, 1].
        let x_self = if cfg.latent_space { z0.add(&v_f32)? } else { z0.add(&v_f32)?.clamp(-1.0, 1.0)? };

        let gt_last = gt_ctx.narrow(1, c_z * (l - 1), c_z)?;
        let gt_last_f32 =
            if gt_last.dtype() == DType::F32 { gt_last } else { gt_last.to_dtype(DType::F32)? };
        let mask_cpu = Tensor::from_slice(lane_mask, [b, 1, 1, 1])?;
        let mask_4d = if device.is_cpu() { mask_cpu } else { mask_cpu.to_device(device)? };
        let keep_gt = mask_4d.rsub_scalar(1.0)?;
        let next_last = x_self.mul(&mask_4d)?.add(&gt_last_f32.mul(&keep_gt)?)?;

        if l == 1 {
            Ok(next_last)
        } else {
            let prefix = gt_ctx.narrow(1, 0, c_z * (l - 1))?;
            let prefix_f32 =
                if prefix.dtype() == DType::F32 { prefix } else { prefix.to_dtype(DType::F32)? };
            Ok(Tensor::cat(&[prefix_f32, next_last], 1)?)
        }
    })
}

fn mask_done_lanes(
    h_cur: Tensor,
    batch: &SequenceBatch,
    b: usize,
    steps: usize,
    act_step: usize,
    device: Device,
) -> Result<Tensor> {
    if batch.dones.len() < b * steps {
        return Ok(h_cur);
    }
    let mut any_done = false;
    let mut keep = Vec::with_capacity(b);
    for bi in 0..b {
        let is_done = batch.dones[bi * steps + act_step] != 0;
        any_done |= is_done;
        keep.push(if is_done { 0.0f32 } else { 1.0f32 });
    }
    if !any_done {
        return Ok(h_cur);
    }
    let mut mask = Tensor::from_vec(keep, [b, 1, 1, 1])?;
    if h_cur.dtype() != DType::F32 {
        mask = mask.to_dtype(h_cur.dtype())?;
    }
    if !device.is_cpu() {
        mask = mask.to_device(device)?;
    }
    Ok(h_cur.mul(&mask)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{WorldModelConfig, WorldScale};

    #[test]
    fn unpack_batch_masks_padded_step_mask_slots_to_null_tokens() {
        let frames = vec![0.0f32; 4 * 3 * 8 * 8];
        let step_mask = vec![0u8, 1, 1];
        let batch_disc = SequenceBatch {
            frames: frames.clone(),
            frames_u8: Vec::new(),
            shape: [1, 4, 3, 8, 8],
            actions_discrete: vec![2, 1, 3],
            actions_continuous: Vec::new(),
            action_dim: 0,
            rewards: vec![0.0; 3],
            dones: vec![0u8; 3],
            frame_mask: vec![0, 1, 1, 1],
            step_mask: step_mask.clone(),
            meta: Vec::new(),
        };
        let cfg_d = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            3,
            WorldActionConfig::Discrete { num_actions: 5 },
        );
        let (_, _, act_d, _, _) =
            unpack_batch_step(&batch_disc, 0, &cfg_d, false, false, Device::Cpu).unwrap();
        assert_eq!(act_d.dims(), [1, 3]);
        assert_eq!(act_d.to_vec::<u32>().unwrap(), vec![5, 1, 3]);

        let batch_cont = SequenceBatch {
            frames,
            frames_u8: Vec::new(),
            shape: [1, 4, 3, 8, 8],
            actions_discrete: Vec::new(),
            actions_continuous: vec![0.9, -0.8, 0.25, -0.5, 0.1, 0.2],
            action_dim: 2,
            rewards: vec![0.0; 3],
            dones: vec![0u8; 3],
            frame_mask: vec![0, 1, 1, 1],
            step_mask,
            meta: Vec::new(),
        };
        let cfg_c =
            WorldModelConfig::new(WorldScale::TinyTest, [8, 8], 3, WorldActionConfig::Continuous { dim: 2 });
        let (_, _, act_c, _, _) =
            unpack_batch_step(&batch_cont, 0, &cfg_c, false, false, Device::Cpu).unwrap();
        assert_eq!(act_c.dims(), [1, 3, 3]);
        assert_eq!(act_c.to_vec::<f32>().unwrap(), vec![0.0, 0.0, 0.0, 0.25, -0.5, 1.0, 0.1, 0.2, 1.0]);
    }

    #[test]
    fn bptt_done_boundary_zeros_state_and_cuts_gradients_on_terminated_and_truncated_lanes() {
        use crate::config::WorldScale;
        use crate::flow::{FlowObjective, FlowObjectiveConfig};
        use crate::model::FlowWorldModel;
        use folo_core::no_grad;
        use folo_nn::Module;

        let mut rng = Rng::seed(99);
        let cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            2,
            WorldActionConfig::Discrete { num_actions: 2 },
        )
        .with_memory_channels(8)
        .with_reward_done(false);
        let model = FlowWorldModel::new(cfg.clone(), &mut rng).unwrap();
        {
            let _g = no_grad();
            for (name, p) in model.named_parameters() {
                if name.starts_with("out_conv.") || name.contains("fuse_out") {
                    p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.3, &mut rng)).unwrap();
                }
            }
        }

        // B = 3, T = 4 (context_len = 2, bptt_steps = 2 => steps = 3).
        // Step k=0 uses act_step = 1: lane 0 = Running(0), lane 1 = Terminated(1), lane 2 = Truncated(2).
        let mut frames = vec![0.0f32; 3 * 4 * 3 * 8 * 8];
        rng.fill_normal(&mut frames, 0.0, 0.4);
        let batch = SequenceBatch {
            frames,
            frames_u8: Vec::new(),
            shape: [3, 4, 3, 8, 8],
            actions_discrete: vec![0, 1, 0, 0, 1, 0, 0, 1, 0],
            actions_continuous: Vec::new(),
            action_dim: 0,
            rewards: Vec::new(),
            dones: vec![
                0, 0, 0, // lane 0: Running at act_step=1
                0, 1, 0, // lane 1: Terminated at act_step=1
                0, 2, 0, // lane 2: Truncated at act_step=1
            ],
            frame_mask: vec![1; 3 * 4],
            step_mask: vec![1; 3 * 3],
            meta: Vec::new(),
        };

        let obj = FlowObjective::new(FlowObjectiveConfig {
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            t_zero_prob: 1.0,
            ..FlowObjectiveConfig::default()
        })
        .unwrap();

        // End-to-end production path runs cleanly even with predict_reward_done = false & has_dones = false.
        let (tot_opt, loss, finite) = compute_bptt_microbatch(
            &obj,
            &model,
            &batch,
            &cfg,
            BpttOptions {
                bptt_steps: 2,
                has_rewards: false,
                has_dones: false,
                self_forcing_prob: 0.0,
                device: Device::Cpu,
            },
            &mut Rng::seed(7),
        )
        .unwrap();
        assert!(finite && loss.total.is_finite());
        assert!(tot_opt.is_some());

        // Directly prove forward masking AND backward gradient cut through the real model graph on step 1.
        let h0_leaf = Tensor::randn([3, 8, 1, 1], 0.0, 0.5, &mut rng).requires_grad_();
        let h_masked = mask_done_lanes(h0_leaf.clone(), &batch, 3, 3, 1, Device::Cpu).unwrap();
        let masked_vals = h_masked.detach().to_vec::<f32>().unwrap();
        assert!(masked_vals[0..8].iter().any(|v| v.abs() > 1e-5), "lane 0 (Running) must stay live");
        assert!(masked_vals[8..16].iter().all(|&v| v == 0.0), "lane 1 (Terminated) state must be zeroed");
        assert!(masked_vals[16..24].iter().all(|&v| v == 0.0), "lane 2 (Truncated) state must be zeroed");

        let (x1_1, ctx_1, act_1, _, _) =
            unpack_batch_step(&batch, 1, &cfg, false, false, Device::Cpu).unwrap();
        let (fl1, _) = obj
            .compute_loss_tensors_with_memory(
                &model,
                &x1_1,
                &ctx_1,
                &act_1,
                None,
                None,
                Some(&h_masked),
                &mut Rng::seed(11),
            )
            .unwrap();
        let grads = fl1.total.backward().unwrap();
        let dh0 = grads.get(&h0_leaf).expect("grad for h0_leaf").to_vec::<f32>().unwrap();
        assert!(dh0[0..8].iter().any(|v| v.abs() > 1e-6), "lane 0 (Running) must receive BPTT gradient");
        assert!(dh0[8..16].iter().all(|&v| v == 0.0), "lane 1 (Terminated) BPTT gradient must be zeroed");
        assert!(dh0[16..24].iter().all(|&v| v == 0.0), "lane 2 (Truncated) BPTT gradient must be zeroed");
    }

    #[test]
    fn bptt_self_forcing_respects_boundaries_clamping_zero_overhead_and_memory_grad() {
        use std::sync::Mutex;

        use crate::config::WorldScale;
        use crate::flow::{FlowObjective, FlowObjectiveConfig};
        use crate::model::{VelocityOutput, WorldModel};
        use folo_core::is_grad_enabled;
        use folo_nn::Module;

        #[derive(Clone)]
        struct CallRecord {
            grad_enabled: bool,
            t_vals: Vec<f32>,
            tau_vals: Vec<f32>,
            ctx_slots: Vec<Vec<f32>>, // per lane: first pixel of each context slot 0..L
            has_memory: bool,
            mem_first_per_lane: Vec<f32>,
        }

        struct SpyBpttModel {
            cfg: WorldModelConfig,
            pred_target: f32,
            scale: Tensor,
            calls: Mutex<Vec<CallRecord>>,
        }

        impl Module for SpyBpttModel {}

        impl WorldModel for SpyBpttModel {
            fn config(&self) -> &WorldModelConfig {
                &self.cfg
            }
            fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
                (self.cfg.memory_channels > 0).then_some([
                    batch,
                    self.cfg.memory_channels,
                    latent_hw[0] / 8,
                    latent_hw[1] / 8,
                ])
            }
            fn predict_velocity(
                &self,
                x_t: &Tensor,
                context: &Tensor,
                t: &Tensor,
                tau: &Tensor,
                action: &Tensor,
            ) -> Result<VelocityOutput> {
                self.predict_velocity_with_memory(x_t, context, t, tau, action, None)
            }
            fn predict_velocity_with_memory(
                &self,
                x_t: &Tensor,
                context: &Tensor,
                t: &Tensor,
                tau: &Tensor,
                _action: &Tensor,
                memory: Option<&Tensor>,
            ) -> Result<VelocityOutput> {
                let (b, c_z, h, w) = x_t.dims4()?;
                let l = self.cfg.context_len;
                let ctx_vals = context.detach().to_vec::<f32>()?;
                let slot_elems = c_z * h * w;
                let mut ctx_slots = Vec::with_capacity(b);
                for bi in 0..b {
                    let mut slots = Vec::with_capacity(l);
                    for s in 0..l {
                        slots.push(ctx_vals[(bi * l + s) * slot_elems]);
                    }
                    ctx_slots.push(slots);
                }
                let mem_first_per_lane = match memory {
                    Some(m) => {
                        let mv = m.detach().to_vec::<f32>()?;
                        let lane_elems = mv.len() / b;
                        (0..b).map(|bi| mv[bi * lane_elems]).collect()
                    }
                    None => Vec::new(),
                };
                self.calls.lock().unwrap().push(CallRecord {
                    grad_enabled: is_grad_enabled(),
                    t_vals: t.detach().to_vec::<f32>()?,
                    tau_vals: tau.detach().to_vec::<f32>()?,
                    ctx_slots,
                    has_memory: memory.is_some(),
                    mem_first_per_lane,
                });

                // At t = 0: z0 + velocity = pred_target (2.75 > 1.0) so we directly distinguish
                // pixel-space clamping (1.0) from latent-space unclamped (2.75).
                let target_t =
                    Tensor::full_with([b, c_z, h, w], self.pred_target as f64, DType::F32, Device::Cpu)?;
                let mut velocity = target_t.sub(x_t)?;
                let memory_out = if self.cfg.memory_channels > 0 {
                    let m_shape = [b, self.cfg.memory_channels, h / 8, w / 8];
                    let base = match memory {
                        Some(m) => m.add_scalar(1.0)?,
                        None => Tensor::full_with(m_shape, 1.0, DType::F32, Device::Cpu)?,
                    };
                    let h_next = base.mul(&self.scale)?;
                    // Couple velocity to h_next so backward from step k flows through h_{k-1} to step 0.
                    let mem_bias = h_next.mean_all()?.mul_scalar(1e-4)?;
                    velocity = velocity.add(&mem_bias)?;
                    Some(h_next)
                } else {
                    None
                };
                Ok(VelocityOutput { velocity, reward: None, done_logits: None, memory_out })
            }
        }

        let make_batch = |b: usize, t: usize, c_z: usize, dones: Vec<u8>, step_mask: Vec<u8>| {
            let plane = c_z * 8 * 8;
            let mut frames = Vec::with_capacity(b * t * plane);
            for bi in 0..b {
                for fi in 0..t {
                    // Distinct per-(lane, frame) GT values in [-0.8, 0.8].
                    let val = -0.8 + (bi * t + fi) as f32 * 0.05;
                    frames.extend(std::iter::repeat_n(val, plane));
                }
            }
            let steps = t - 1;
            SequenceBatch {
                frames,
                frames_u8: Vec::new(),
                shape: [b, t, c_z, 8, 8],
                actions_discrete: vec![1u32; b * steps],
                actions_continuous: Vec::new(),
                action_dim: 0,
                rewards: Vec::new(),
                dones,
                frame_mask: vec![1u8; b * t],
                step_mask,
                meta: Vec::new(),
            }
        };

        let obj = FlowObjective::new(FlowObjectiveConfig {
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            t_zero_prob: 0.0,
            ..FlowObjectiveConfig::default()
        })
        .unwrap();

        // B = 4, L = 2, bptt_steps = 3 => T = 5, steps = 4.
        // Step k=0 uses act_step = 1; step k=1 uses act_step = 2.
        // Lane 0: Running throughout.
        // Lane 1: Terminated at step k=0 (act_step=1), Running at step k=1 (act_step=2).
        // Lane 2: Truncated at step k=0 (act_step=1), Running at step k=1 (act_step=2).
        // Lane 3: Left-padded at step k=0 (step_mask[act_step=1]=0), valid at step k=1.
        let batch = make_batch(
            4,
            5,
            3,
            vec![
                0, 0, 0, 0, // lane 0: Running
                0, 1, 0, 0, // lane 1: Terminated at step 0
                0, 2, 0, 0, // lane 2: Truncated at step 0
                0, 0, 0, 0, // lane 3: Running (but left-padded at step 0)
            ],
            vec![
                1, 1, 1, 1, // lane 0
                1, 1, 1, 1, // lane 1
                1, 1, 1, 1, // lane 2
                0, 0, 1, 1, // lane 3: step_mask[1] == 0
            ],
        );

        let pixel_cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_memory_channels(4)
        .with_reward_done(false);

        // 1. self_forcing_prob == 0.0 -> zero extra forward passes, exact 3 calls.
        let spy_off = SpyBpttModel {
            cfg: pixel_cfg.clone(),
            pred_target: 2.75,
            scale: Tensor::from_slice(&[1.0f32], [1]).unwrap().requires_grad_(),
            calls: Mutex::new(Vec::new()),
        };
        let (tot_off, _, fin_off) = compute_bptt_microbatch(
            &obj,
            &spy_off,
            &batch,
            &pixel_cfg,
            BpttOptions {
                bptt_steps: 3,
                has_rewards: false,
                has_dones: false,
                self_forcing_prob: 0.0,
                device: Device::Cpu,
            },
            &mut Rng::seed(10),
        )
        .unwrap();
        assert!(fin_off && tot_off.is_some());
        assert_eq!(spy_off.calls.lock().unwrap().len(), 3, "sf_prob=0 must execute zero extra forwards");

        // 2. Pixel-space self_forcing_prob == 1.0 -> 3 train calls + 2 no_grad SF calls (at k=1 and k=2).
        let spy_px = SpyBpttModel {
            cfg: pixel_cfg.clone(),
            pred_target: 2.75,
            scale: Tensor::from_slice(&[1.0f32], [1]).unwrap().requires_grad_(),
            calls: Mutex::new(Vec::new()),
        };
        let (tot_px, _, fin_px) = compute_bptt_microbatch(
            &obj,
            &spy_px,
            &batch,
            &pixel_cfg,
            BpttOptions {
                bptt_steps: 3,
                has_rewards: false,
                has_dones: false,
                self_forcing_prob: 1.0,
                device: Device::Cpu,
            },
            &mut Rng::seed(10),
        )
        .unwrap();
        assert!(fin_px);
        let calls = spy_px.calls.lock().unwrap().clone();
        assert_eq!(calls.len(), 5, "expected 3 train + 2 no_grad SF calls");
        // Order: [0]=train(k=0), [1]=SF(k=1), [2]=train(k=1), [3]=SF(k=2), [4]=train(k=2).
        assert!(calls[0].grad_enabled && !calls[0].has_memory);
        assert!(!calls[1].grad_enabled && !calls[1].has_memory, "SF at k=1 uses no_grad and h_in=None");
        assert!(calls[1].t_vals.iter().all(|&v| v == 0.0) && calls[1].tau_vals.iter().all(|&v| v == 0.0));
        assert!(calls[2].grad_enabled && calls[2].has_memory);
        // Step k=1 train context:
        // - Slot 0 (older) stays exact GT for all lanes.
        // - Slot 1 (L - 1) replaced with clamped 1.0 ONLY on lane 0; lanes 1, 2, 3 remain exact GT!
        for (bi, slots) in calls[2].ctx_slots.iter().enumerate() {
            let gt_s0 = -0.8 + (bi * 5 + 1) as f32 * 0.05;
            let gt_s1 = -0.8 + (bi * 5 + 2) as f32 * 0.05;
            assert!((slots[0] - gt_s0).abs() < 1e-5, "lane {bi} slot 0 must stay GT");
            if bi == 0 {
                assert!(
                    (slots[1] - 1.0).abs() < 1e-4,
                    "lane 0 pixel-space SF must clamp 2.75 -> 1.0, got {}",
                    slots[1]
                );
            } else {
                assert!(
                    (slots[1] - gt_s1).abs() < 1e-5,
                    "ineligible lane {bi} must stay exact GT {gt_s1}, got {}",
                    slots[1]
                );
            }
        }
        // SF at k=2 uses no_grad + detached incoming h_1 (where lanes 1 & 2 were zeroed by done mask!).
        assert!(!calls[3].grad_enabled && calls[3].has_memory);
        assert!((calls[3].mem_first_per_lane[0] - 1.0).abs() < 1e-5, "lane 0 incoming memory live");
        assert_eq!(calls[3].mem_first_per_lane[1], 0.0, "lane 1 incoming memory zeroed after done=1");
        assert_eq!(calls[3].mem_first_per_lane[2], 0.0, "lane 2 incoming memory zeroed after done=2");
        assert!((calls[3].mem_first_per_lane[3] - 1.0).abs() < 1e-5, "lane 3 incoming memory live");
        // Step k=2 train context: all 4 lanes are valid & non-done at step k=1 -> all 4 get clamped 1.0!
        assert!(calls[4].grad_enabled && calls[4].has_memory);
        for (bi, slots) in calls[4].ctx_slots.iter().enumerate() {
            assert!(
                (slots[1] - 1.0).abs() < 1e-4,
                "lane {bi} at k=2 should be self-forced to 1.0, got {}",
                slots[1]
            );
        }
        // Differentiable BPTT gradient still flows through `h` to `scale`.
        let grads = tot_px.unwrap().backward().unwrap();
        let g_scale = grads.get(&spy_px.scale).expect("grad for scale").item::<f32>().unwrap();
        assert!(
            g_scale.is_finite() && g_scale.abs() > 0.0,
            "BPTT grad through memory must flow, got {g_scale}"
        );

        // 3. Latent-space (`latent_space = true`) keeps predictions unclamped (`2.75 > 1.0`), for L=1 and L=2.
        for l in [1usize, 2] {
            let lat_cfg = WorldModelConfig::new(
                WorldScale::TinyTest,
                [32, 32],
                l,
                WorldActionConfig::Discrete { num_actions: 4 },
            )
            .with_latent_channels(4)
            .with_memory_channels(4);
            let t_lat = l + 2;
            let lat_batch = make_batch(1, t_lat, 4, vec![0u8; t_lat - 1], vec![1u8; t_lat - 1]);
            let spy_lat = SpyBpttModel {
                cfg: lat_cfg.clone(),
                pred_target: 2.75,
                scale: Tensor::from_slice(&[1.0f32], [1]).unwrap().requires_grad_(),
                calls: Mutex::new(Vec::new()),
            };
            let (_, _, fin_lat) = compute_bptt_microbatch(
                &obj,
                &spy_lat,
                &lat_batch,
                &lat_cfg,
                BpttOptions {
                    bptt_steps: 2,
                    has_rewards: false,
                    has_dones: false,
                    self_forcing_prob: 1.0,
                    device: Device::Cpu,
                },
                &mut Rng::seed(12),
            )
            .unwrap();
            assert!(fin_lat);
            let lat_calls = spy_lat.calls.lock().unwrap();
            assert_eq!(lat_calls.len(), 3);
            let got_last = lat_calls[2].ctx_slots[0][l - 1];
            assert!(
                (got_last - 2.75).abs() < 1e-3,
                "latent-space (L={l}) BPTT SF must stay unclamped (~2.75), got {got_last}"
            );
        }

        // 4. All lanes ineligible at k=0 -> zero extra no_grad forward even with self_forcing_prob = 1.0.
        let all_done_batch = make_batch(2, 4, 3, vec![0, 1, 0, 0, 2, 0], vec![1; 6]);
        let spy_skip = SpyBpttModel {
            cfg: pixel_cfg.clone(),
            pred_target: 2.75,
            scale: Tensor::from_slice(&[1.0f32], [1]).unwrap().requires_grad_(),
            calls: Mutex::new(Vec::new()),
        };
        let (_, _, fin_skip) = compute_bptt_microbatch(
            &obj,
            &spy_skip,
            &all_done_batch,
            &pixel_cfg,
            BpttOptions {
                bptt_steps: 2,
                has_rewards: false,
                has_dones: false,
                self_forcing_prob: 1.0,
                device: Device::Cpu,
            },
            &mut Rng::seed(15),
        )
        .unwrap();
        assert!(fin_skip);
        assert_eq!(
            spy_skip.calls.lock().unwrap().len(),
            2,
            "all-boundary batch must skip no_grad SF forward pass"
        );
    }
}
