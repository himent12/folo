//! Per-step `SequenceBatch` unpacking with interior episode-boundary masking for BPTT unrolling.

use folo_core::{Device, Tensor};
use folo_data::world::SequenceBatch;

use crate::config::{WorldActionConfig, WorldModelConfig};
use crate::error::{Result, WorldError};

/// Unpacked `(x1, context, action, reward, done)` tensors for one BPTT unroll step.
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

    // If an interior episode boundary (`dones != 0`) occurred within the context window prior to
    // `act_step`, find the first post-boundary slot so pre-reset frames use `RepeatFirst` padding
    // and pre-reset actions use null tokens — preventing cross-episode leakage when `context_len > 1`.
    let has_done_slice = batch.dones.len() >= b * steps;
    let mut ep_start_slots = vec![0usize; b];
    if has_done_slice && l > 1 {
        for (bi, start_slot) in ep_start_slots.iter_mut().enumerate() {
            let mut s0 = 0usize;
            for slot in 0..(l - 1) {
                if batch.dones[bi * steps + step_offset + slot] != 0 {
                    s0 = slot + 1;
                }
            }
            *start_slot = s0;
        }
    }

    for (bi, &ep_start) in ep_start_slots.iter().enumerate() {
        let base = bi * t * frame_elems + step_offset * frame_elems;
        if ep_start == 0 {
            ctx_buf.extend_from_slice(&batch.frames[base..base + ctx_elems]);
        } else {
            let first_off = base + ep_start * frame_elems;
            let first_frame = &batch.frames[first_off..first_off + frame_elems];
            for _ in 0..ep_start {
                ctx_buf.extend_from_slice(first_frame);
            }
            ctx_buf.extend_from_slice(&batch.frames[first_off..base + ctx_elems]);
        }
        let x1_off = base + ctx_elems;
        x1_buf.extend_from_slice(&batch.frames[x1_off..x1_off + frame_elems]);
    }

    let mut ctx = Tensor::from_vec(ctx_buf, [b, c_z * l, h, w])?;
    let mut x1 = Tensor::from_vec(x1_buf, [b, c_z, h, w])?;
    let mut act = match cfg.action {
        WorldActionConfig::Discrete { num_actions } => {
            let null_idx = num_actions as u32;
            let mut a = Vec::with_capacity(b * l);
            for (bi, &ep_start) in ep_start_slots.iter().enumerate() {
                for slot in 0..l {
                    let t_step = step_offset + slot;
                    let idx = bi * steps + t_step;
                    let valid = slot >= ep_start
                        && (t_step == act_step || batch.step_mask.get(idx).copied().unwrap_or(1) != 0);
                    a.push(if valid { batch.actions_discrete[idx] } else { null_idx });
                }
            }
            Tensor::from_vec(a, [b, l])?
        }
        WorldActionConfig::Continuous { dim } => {
            let mut a = Vec::with_capacity(b * l * (dim + 1));
            for (bi, &ep_start) in ep_start_slots.iter().enumerate() {
                for slot in 0..l {
                    let t_step = step_offset + slot;
                    let idx = bi * steps + t_step;
                    let valid = slot >= ep_start
                        && (t_step == act_step || batch.step_mask.get(idx).copied().unwrap_or(1) != 0);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::WorldScale;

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
            frame_boxes: None,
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
            frame_boxes: None,
        };
        let cfg_c =
            WorldModelConfig::new(WorldScale::TinyTest, [8, 8], 3, WorldActionConfig::Continuous { dim: 2 });
        let (_, _, act_c, _, _) =
            unpack_batch_step(&batch_cont, 0, &cfg_c, false, false, Device::Cpu).unwrap();
        assert_eq!(act_c.dims(), [1, 3, 3]);
        assert_eq!(act_c.to_vec::<f32>().unwrap(), vec![0.0, 0.0, 0.0, 0.25, -0.5, 1.0, 0.1, 0.2, 1.0]);
    }
}
