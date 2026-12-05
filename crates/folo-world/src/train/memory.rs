//! Multi-step truncated BPTT unrolling and `SequenceBatch` unpacking helpers for [`super::WorldTrainer`].

use folo_api::WorldLoss;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, with_autocast};
use folo_data::world::SequenceBatch;

use crate::config::{WorldActionConfig, WorldModelConfig};
use crate::error::{Result, WorldError};
use crate::flow::{FlowLossTensors, FlowObjective};
use crate::model::FlowWorldModel;

pub(super) type UnpackedStep = (Tensor, Tensor, Tensor, Option<Tensor>, Option<Tensor>);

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

/// Unroll `bptt_steps` consecutive steps over `batch`, threading `SpatialMemoryCell`'s recurrent
/// hidden state `h_0 -> h_1 -> ... -> h_{K-1}` through autograd and averaging the differentiable
/// loss across all unroll steps.
///
/// Episode boundaries (`batch.dones[bi * steps + act_step] != 0`, covering both `Terminated` and
/// `Truncated`) zero the recurrent state and cut BPTT gradients on the corresponding batch lanes
/// before the next unroll step. All scalar loss components accumulate on-device across the unroll
/// and are downloaded in a single packed GPU->CPU transfer before returning.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_bptt_microbatch(
    objective: &FlowObjective,
    model: &FlowWorldModel,
    batch: &SequenceBatch,
    model_cfg: &WorldModelConfig,
    bptt_steps: usize,
    has_rewards: bool,
    has_dones: bool,
    device: Device,
    flow_rng: &mut Rng,
) -> Result<(Option<Tensor>, WorldLoss, bool)> {
    let [b, t, _, _, _] = batch.shape;
    let need_t = model_cfg.context_len + bptt_steps;
    if t < need_t {
        return Err(WorldError::Invalid(format!(
            "SequenceBatch temporal length {t} is smaller than context_len ({}) + bptt_steps ({bptt_steps}) = {need_t}",
            model_cfg.context_len
        )));
    }

    let steps = t - 1;
    let mut h: Option<Tensor> = None;
    let mut total_tensor: Option<Tensor> = None;
    let mut sum_vel: Option<Tensor> = None;
    let mut sum_rew: Option<Tensor> = None;
    let mut sum_done: Option<Tensor> = None;

    for k in 0..bptt_steps {
        let (x1, ctx, act, rew, done) =
            unpack_batch_step(batch, k, model_cfg, has_rewards, has_dones, device)?;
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
            2,
            false,
            false,
            Device::Cpu,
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
}
