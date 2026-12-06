//! Sequence-batch collation & step unpacking helpers for [`crate::dit_train`].

use folo_core::{Device, Tensor};
use folo_data::world::SequenceBatch;
use folo_world::{LatentEpisodeCache, Result, WorldActionConfig, WorldError, WorldModelConfig};

/// Enumerate all `(episode_idx, target0_step)` windows with at least `rollout_len` future steps.
pub fn build_latent_windows(cache: &LatentEpisodeCache, rollout_len: usize) -> Vec<(usize, usize)> {
    let mut windows = Vec::new();
    for ep_idx in 0..cache.len() {
        if let Some(ep) = cache.episode(ep_idx)
            && ep.num_frames > rollout_len
        {
            for t_start in 0..(ep.num_frames - rollout_len) {
                windows.push((ep_idx, t_start));
            }
        }
    }
    windows
}

/// Collate a minibatch of latent episode windows into a [`SequenceBatch`].
pub fn collate_latent_batch(
    cache: &LatentEpisodeCache,
    coords: &[(usize, usize)],
    context_len: usize,
    rollout_len: usize,
    c_z: usize,
    h_z: usize,
    w_z: usize,
) -> Result<SequenceBatch> {
    let b = coords.len();
    let t_len = context_len + rollout_len;
    let steps = t_len - 1;
    let frame_elems = c_z * h_z * w_z;
    let is_cont = cache.action_space().is_continuous();
    let act_dim = if is_cont { cache.action_space().size() } else { 0 };

    let mut frames = Vec::with_capacity(b * t_len * frame_elems);
    let mut actions_discrete = Vec::with_capacity(if is_cont { 0 } else { b * steps });
    let mut actions_continuous = Vec::with_capacity(if is_cont { b * steps * act_dim } else { 0 });
    let mut rewards = Vec::with_capacity(b * steps);
    let mut dones = Vec::with_capacity(b * steps);
    let mut step_mask = Vec::with_capacity(b * steps);
    let mut frame_mask = Vec::with_capacity(b * t_len);

    for &(ep_idx, target0_step) in coords {
        let ep = cache
            .episode(ep_idx)
            .ok_or_else(|| WorldError::Invalid(format!("missing latent episode {ep_idx}")))?;
        let first_idx = target0_step as isize - (context_len as isize - 1);
        for dt in 0..t_len {
            let fi = first_idx + dt as isize;
            frame_mask.push(u8::from(fi >= 0));
            let clamped = fi.clamp(0, (ep.num_frames - 1) as isize) as usize;
            let slice = ep
                .frame_slice(clamped, frame_elems)
                .ok_or_else(|| WorldError::Invalid("latent frame index out of bounds".into()))?;
            frames.extend_from_slice(slice);
        }
        for s in 0..steps {
            let si = first_idx + s as isize;
            let valid = si >= 0 && (si as usize) < ep.num_frames.saturating_sub(1);
            step_mask.push(u8::from(valid));
            if valid {
                let idx = si as usize;
                if is_cont {
                    let off = idx * act_dim;
                    actions_continuous
                        .extend_from_slice(&ep.transitions.actions_continuous[off..off + act_dim]);
                } else {
                    actions_discrete.push(ep.transitions.actions_discrete[idx]);
                }
                rewards.push(ep.transitions.rewards.as_ref().map_or(0.0, |r| r[idx]));
                dones.push(ep.transitions.dones.as_ref().map_or(0, |d| u8::from(d[idx].is_done())));
            } else {
                if is_cont {
                    actions_continuous.extend(std::iter::repeat_n(0.0f32, act_dim));
                } else {
                    actions_discrete.push(0);
                }
                rewards.push(0.0);
                dones.push(0);
            }
        }
    }

    Ok(SequenceBatch {
        frames,
        frames_u8: Vec::new(),
        shape: [b, t_len, c_z, h_z, w_z],
        actions_discrete,
        actions_continuous,
        action_dim: act_dim,
        rewards,
        dones,
        frame_mask,
        step_mask,
        meta: Vec::new(),
    })
}

/// Device-resident `(x1, context, action, reward, done)` tensors for one BPTT step.
pub type UnpackedDitStep = (Tensor, Tensor, Tensor, Option<Tensor>, Option<Tensor>);

/// Unpack one BPTT step `step_offset` into device-resident `(x1, context, action, reward, done)`.
pub fn unpack_step(
    batch: &SequenceBatch,
    step_offset: usize,
    cfg: &WorldModelConfig,
    device: Device,
) -> Result<UnpackedDitStep> {
    let [b, t, c, h, w] = batch.shape;
    let l = cfg.context_len;
    let c_z = cfg.latent_channels;
    if c != c_z || t < l + step_offset + 1 {
        return Err(WorldError::Invalid(format!(
            "DiT batch shape {:?} incompatible with c_z={c_z}, L={l}, step={step_offset}",
            batch.shape
        )));
    }
    let frame_elems = c_z * h * w;
    let ctx_elems = l * frame_elems;
    let steps = t - 1;
    let act_step = step_offset + l - 1;

    let mut ctx_buf = Vec::with_capacity(b * ctx_elems);
    let mut x1_buf = Vec::with_capacity(b * frame_elems);
    for bi in 0..b {
        let base = bi * t * frame_elems + step_offset * frame_elems;
        ctx_buf.extend_from_slice(&batch.frames[base..base + ctx_elems]);
        x1_buf.extend_from_slice(&batch.frames[base + ctx_elems..base + ctx_elems + frame_elems]);
    }
    let mut ctx = Tensor::from_vec(ctx_buf, [b, c_z * l, h, w])?;
    let mut x1 = Tensor::from_vec(x1_buf, [b, c_z, h, w])?;

    let mut act = match cfg.action {
        WorldActionConfig::Discrete { num_actions } => {
            let null_idx = num_actions as u32;
            let mut a = Vec::with_capacity(b * l);
            for bi in 0..b {
                for slot in 0..l {
                    let idx = bi * steps + step_offset + slot;
                    let valid = (slot + 1 == l) || batch.step_mask.get(idx).copied().unwrap_or(1) != 0;
                    a.push(if valid { batch.actions_discrete[idx] } else { null_idx });
                }
            }
            Tensor::from_vec(a, [b, l])?
        }
        WorldActionConfig::Continuous { dim } => {
            let mut a = Vec::with_capacity(b * l * (dim + 1));
            for bi in 0..b {
                for slot in 0..l {
                    let idx = bi * steps + step_offset + slot;
                    let valid = (slot + 1 == l) || batch.step_mask.get(idx).copied().unwrap_or(1) != 0;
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

    let mut rew = if cfg.predict_reward_done && !batch.rewards.is_empty() {
        let r: Vec<f32> = (0..b).map(|bi| batch.rewards[bi * steps + act_step]).collect();
        Some(Tensor::from_vec(r, [b])?)
    } else {
        None
    };
    let mut done = if cfg.predict_reward_done && !batch.dones.is_empty() {
        let d: Vec<u8> = (0..b).map(|bi| u8::from(batch.dones[bi * steps + act_step] == 1)).collect();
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
