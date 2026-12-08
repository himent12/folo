//! Multi-step truncated BPTT unrolling and `SequenceBatch` unpacking helpers for [`super::WorldTrainer`].

mod self_forcing;
mod unpack;

use folo_api::WorldLoss;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_autocast};
use folo_data::world::SequenceBatch;

use self_forcing::{apply_bptt_self_forcing, select_bptt_sf_lanes};
use unpack::unpack_batch_step;

use crate::config::WorldModelConfig;
use crate::error::{Result, WorldError};
use crate::flow::{FlowLossTensors, FlowObjective, apply_context_noise};
use crate::model::WorldModel;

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
    /// Diffusion Forcing per-frame context noise standard deviation (`0.0` disables).
    pub context_noise_std: f32,
    /// Target compute device.
    pub device: Device,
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
    teacher: Option<&W>,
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
            let selected_lanes =
                select_bptt_sf_lanes(batch, b, steps, prev_act_step, opts.self_forcing_prob, flow_rng);
            if !selected_lanes.is_empty() {
                ctx = apply_bptt_self_forcing(
                    model,
                    &ctx,
                    &prev_ctx,
                    &prev_act,
                    prev_h_in.as_ref(),
                    &selected_lanes,
                    flow_rng,
                )?;
            }
        }

        let h_in_detached =
            if sf_active && k + 1 < bptt_steps { h.as_ref().map(Tensor::detach) } else { None };
        let ctx_in = if opts.context_noise_std > 0.0 {
            apply_context_noise(
                &ctx,
                model_cfg.context_len,
                model_cfg.latent_channels,
                opts.context_noise_std,
                model_cfg.latent_space,
                flow_rng,
            )?
        } else {
            ctx.clone()
        };
        let (fl, h_next) = objective.compute_loss_tensors_with_memory_and_teacher(
            model,
            teacher,
            &x1,
            &ctx_in,
            &act,
            rew.as_ref(),
            done.as_ref(),
            h.as_ref(),
            flow_rng,
        )?;

        if sf_active && k + 1 < bptt_steps {
            prev_step = Some((ctx, act, h_in_detached));
        }

        // Reset hidden state and sever BPTT gradients on any lane that ended an episode or was
        // left-padded at step `k`.
        h = if k + 1 < bptt_steps {
            match h_next {
                Some(h_cur) => {
                    Some(mask_boundary_lanes(h_cur, batch, b, steps, k + model_cfg.context_len - 1, device)?)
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
        let packed = FlowLossTensors {
            total: avg_tot.clone(),
            velocity: avg_vel,
            reward: avg_rew,
            done: avg_done,
            shortcut: None,
        };
        Ok((avg_tot, packed))
    })?;

    let [flow, reward, done, _shortcut, total] = packed.download_scalars(device)?;
    let loss = WorldLoss { flow, reward, done, total };
    if !total.is_finite() {
        return Ok((None, loss, false));
    }
    Ok((Some(avg_tensor), loss, true))
}

fn mask_boundary_lanes(
    h_cur: Tensor,
    batch: &SequenceBatch,
    b: usize,
    steps: usize,
    act_step: usize,
    device: Device,
) -> Result<Tensor> {
    let has_dones = batch.dones.len() >= b * steps;
    let has_step_mask = batch.step_mask.len() >= b * steps;
    if !has_dones && !has_step_mask {
        return Ok(h_cur);
    }
    let mut any_reset = false;
    let mut keep = Vec::with_capacity(b);
    for bi in 0..b {
        let idx = bi * steps + act_step;
        let is_done = has_dones && batch.dones[idx] != 0;
        let is_padded = has_step_mask && batch.step_mask[idx] == 0;
        let reset = is_done || is_padded;
        any_reset |= reset;
        keep.push(if reset { 0.0f32 } else { 1.0f32 });
    }
    if !any_reset {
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
    use crate::config::{WorldActionConfig, WorldModelConfig, WorldScale};
    use crate::flow::{FlowObjective, FlowObjectiveConfig};
    use crate::model::FlowWorldModel;
    use folo_core::no_grad;
    use folo_nn::Module;

    #[test]
    fn bptt_done_boundary_zeros_state_and_cuts_gradients_on_terminated_and_truncated_lanes() {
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
            frame_boxes: None,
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
            None,
            &batch,
            &cfg,
            BpttOptions {
                bptt_steps: 2,
                has_rewards: false,
                has_dones: false,
                self_forcing_prob: 0.0,
                context_noise_std: 0.0,
                device: Device::Cpu,
            },
            &mut Rng::seed(7),
        )
        .unwrap();
        assert!(finite && loss.total.is_finite());
        assert!(tot_opt.is_some());

        // Directly prove forward masking AND backward gradient cut through the real model graph on step 1.
        let h0_leaf = Tensor::randn([3, 8, 1, 1], 0.0, 0.5, &mut rng).requires_grad_();
        let h_masked = mask_boundary_lanes(h0_leaf.clone(), &batch, 3, 3, 1, Device::Cpu).unwrap();
        let masked_vals = h_masked.detach().to_vec::<f32>().unwrap();
        assert!(masked_vals[0..8].iter().any(|v| v.abs() > 1e-5), "lane 0 (Running) must stay live");
        assert!(masked_vals[8..16].iter().all(|&v| v == 0.0), "lane 1 (Terminated) state must be zeroed");
        assert!(masked_vals[16..24].iter().all(|&v| v == 0.0), "lane 2 (Truncated) state must be zeroed");

        let (x1_1, ctx_1, act_1, _, _) =
            unpack_batch_step(&batch, 1, &cfg, false, false, Device::Cpu).unwrap();
        let (fl1, _) = obj
            .compute_loss_tensors_with_memory_and_teacher(
                &model,
                None,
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
}
