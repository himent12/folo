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

fn select_bptt_sf_lanes(
    batch: &SequenceBatch,
    b: usize,
    steps: usize,
    prev_act_step: usize,
    self_forcing_prob: f32,
    rng: &mut Rng,
) -> Vec<u32> {
    let has_step_mask = batch.step_mask.len() >= b * steps;
    let has_dones = batch.dones.len() >= b * steps;
    let mut selected = Vec::new();
    for bi in 0..b {
        let prev_idx = bi * steps + prev_act_step;
        let step_ok = !has_step_mask || batch.step_mask[prev_idx] != 0;
        let not_done = !has_dones || batch.dones[prev_idx] == 0;
        if step_ok && not_done && (self_forcing_prob >= 1.0 || rng.next_f32() < self_forcing_prob) {
            selected.push(bi as u32);
        }
    }
    selected
}

/// Generate detached (`no_grad`) 1-step `t = 0` predictions `x1_hat` from step `k - 1`'s
/// `(prev_ctx, prev_act, prev_h_in)` **only** for `selected_lanes`, and substitute slot `L - 1`
/// of step `k`'s `gt_ctx` via `index_select` (compacting the forward batch to `selected_lanes.len()`
/// and avoiding `0.0 * Inf/NaN` arithmetic on unselected lanes).
///
/// Pixel-space predictions (`!model.config().latent_space`) are clamped to `[-1, 1]`; latent-space
/// Gaussian latents (`model.config().latent_space == true`) remain unclamped.
fn apply_bptt_self_forcing<W: WorldModel + ?Sized>(
    model: &W,
    gt_ctx: &Tensor,
    prev_ctx: &Tensor,
    prev_act: &Tensor,
    prev_h_in: Option<&Tensor>,
    selected_lanes: &[u32],
    rng: &mut Rng,
) -> Result<Tensor> {
    let (b, cc, h, w) = gt_ctx.dims4()?;
    let k_sel = selected_lanes.len();
    debug_assert!(k_sel >= 1 && k_sel <= b);
    let cfg = model.config();
    let l = cfg.context_len;
    let c_z = cfg.latent_channels;
    debug_assert_eq!(cc, c_z * l);
    let device = gt_ctx.device();

    let _ng = no_grad();
    let all_selected = k_sel == b;
    let (in_ctx, in_act, in_h) = if all_selected {
        (prev_ctx.clone(), prev_act.clone(), prev_h_in.cloned())
    } else {
        let sel_cpu = Tensor::from_slice(selected_lanes, [k_sel])?;
        let sel_idx = if device.is_cpu() { sel_cpu } else { sel_cpu.to_device(device)? };
        let c = prev_ctx.index_select(0, &sel_idx)?;
        let a = prev_act.index_select(0, &sel_idx)?;
        let h_sel = prev_h_in.map(|hm| hm.index_select(0, &sel_idx)).transpose()?;
        (c, a, h_sel)
    };

    let t_zero = Tensor::zeros_with([k_sel], DType::F32, device)?;
    let tau_zero = Tensor::zeros_with([k_sel], DType::F32, device)?;
    let z0 = Tensor::randn_on([k_sel, c_z, h, w], 0.0, 1.0, DType::F32, device, rng)?;
    let pred =
        model.predict_velocity_with_memory(&z0, &in_ctx, &t_zero, &tau_zero, &in_act, in_h.as_ref())?;

    with_autocast(false, || -> Result<Tensor> {
        let v_f32 = if pred.velocity.dtype() == DType::F32 {
            pred.velocity
        } else {
            pred.velocity.to_dtype(DType::F32)?
        };
        // At t = 0, 1-step Euler integrates x1_hat = z0 + 1.0 * v_theta(z0, prev_ctx, 0, 0, prev_act, prev_h_in).
        // Latent-space Gaussian latents must remain unclamped; only pixel-space frames live in [-1, 1].
        let x_self = if cfg.latent_space { z0.add(&v_f32)? } else { z0.add(&v_f32)?.clamp(-1.0, 1.0)? };

        let next_last = if all_selected {
            x_self
        } else {
            let gt_last = gt_ctx.narrow(1, c_z * (l - 1), c_z)?;
            let gt_last_f32 =
                if gt_last.dtype() == DType::F32 { gt_last } else { gt_last.to_dtype(DType::F32)? };
            let mut merge: Vec<u32> = (0..b as u32).collect();
            for (pos, &lane) in selected_lanes.iter().enumerate() {
                merge[lane as usize] = (b + pos) as u32;
            }
            let merge_cpu = Tensor::from_slice(&merge, [b])?;
            let merge_idx = if device.is_cpu() { merge_cpu } else { merge_cpu.to_device(device)? };
            Tensor::cat(&[gt_last_f32, x_self], 0)?.index_select(0, &merge_idx)?
        };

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
        let h_masked = mask_boundary_lanes(h0_leaf.clone(), &batch, 3, 3, 1, Device::Cpu).unwrap();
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
    fn bptt_self_forcing_respects_boundaries_clamping_compaction_and_memory_grad() {
        use std::sync::Mutex;

        use crate::config::WorldScale;
        use crate::flow::{FlowObjective, FlowObjectiveConfig};
        use crate::model::{VelocityOutput, WorldModel};
        use folo_core::is_grad_enabled;
        use folo_nn::Module;

        #[derive(Clone)]
        struct CallRecord {
            batch: usize,
            grad_enabled: bool,
            ctx_requires_grad: bool,
            t_vals: Vec<f32>,
            tau_vals: Vec<f32>,
            ctx_slots: Vec<Vec<f32>>,
            act_slots: Vec<Vec<u32>>,
            has_memory: bool,
            mem_first_per_lane: Vec<f32>,
        }

        struct SpyBpttModel {
            cfg: WorldModelConfig,
            pred_target: f32,
            /// Used ONLY on step `k == 0` (`memory.is_none()`) to emit `h_0` without affecting step-0
            /// velocity, so any non-zero gradient on `step0_mem[bi]` strictly proves live BPTT flow
            /// through `h_0 -> h_1 -> ...` on lane `bi`.
            step0_mem: Tensor,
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
                action: &Tensor,
                memory: Option<&Tensor>,
            ) -> Result<VelocityOutput> {
                let (b, c_z, h, w) = x_t.dims4()?;
                let l = self.cfg.context_len;
                let ctx_vals = context.detach().to_vec::<f32>()?;
                let slot_elems = c_z * h * w;
                let ctx_slots =
                    (0..b).map(|bi| (0..l).map(|s| ctx_vals[(bi * l + s) * slot_elems]).collect()).collect();
                let act_vals = action.detach().to_vec::<u32>()?;
                let act_slots = (0..b).map(|bi| act_vals[bi * l..(bi + 1) * l].to_vec()).collect();
                let mem_first_per_lane = match memory {
                    Some(m) => {
                        let mv = m.detach().to_vec::<f32>()?;
                        let lane_elems = mv.len() / b;
                        (0..b).map(|bi| mv[bi * lane_elems]).collect()
                    }
                    None => Vec::new(),
                };
                self.calls.lock().unwrap().push(CallRecord {
                    batch: b,
                    grad_enabled: is_grad_enabled(),
                    ctx_requires_grad: context.requires_grad(),
                    t_vals: t.detach().to_vec::<f32>()?,
                    tau_vals: tau.detach().to_vec::<f32>()?,
                    ctx_slots,
                    act_slots,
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
                    match memory {
                        Some(m) => {
                            let h_next = m.add_scalar(1.0)?;
                            // Couple ONLY step k >= 1 velocity to incoming memory (per-lane) so
                            // `step0_mem` receives gradient iff `h_0` stays attached to step `k >= 1`.
                            let lane_bias =
                                m.narrow(1, 0, 1)?.broadcast_to([b, c_z, h, w])?.mul_scalar(1e-4)?;
                            velocity = velocity.add(&lane_bias)?;
                            Some(h_next)
                        }
                        None => Some(self.step0_mem.narrow(0, 0, b)?.broadcast_to(m_shape)?.contiguous()?),
                    }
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

        // B = 4, L = 2, bptt_steps = 3 => T = 5, steps = 4 (k=0 -> act_step=1; k=1 -> act_step=2).
        // Lane 0: Running; Lane 1: Terminated at k=0; Lane 2: Truncated at k=0; Lane 3: step_mask[1]=0.
        let batch = make_batch(
            4,
            5,
            3,
            vec![0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0],
            vec![1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1],
        );
        let pixel_cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_memory_channels(4)
        .with_reward_done(false);
        let mk_spy = |cfg: WorldModelConfig, b: usize| SpyBpttModel {
            cfg,
            pred_target: 2.75,
            step0_mem: Tensor::ones([b, 1, 1, 1]).requires_grad_(),
            calls: Mutex::new(Vec::new()),
        };

        // 1. self_forcing_prob == 0.0 -> zero extra forward passes, exact 3 calls.
        let spy_off = mk_spy(pixel_cfg.clone(), 4);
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
        assert_eq!(spy_off.calls.lock().unwrap().len(), 3);

        // 2. Pixel-space self_forcing_prob == 1.0 -> compacted SF batch (B_sel=1 at k=1, B_sel=4 at k=2),
        //    interior-boundary RepeatFirst + null action reset, and live multi-step BPTT memory grad.
        let spy_px = mk_spy(pixel_cfg.clone(), 4);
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
        assert!(calls.iter().all(|c| !c.ctx_requires_grad), "context must never require grad");
        // [0]=train(k=0), [1]=SF(k=1, compacted B=1), [2]=train(k=1), [3]=SF(k=2, B=4), [4]=train(k=2).
        assert!(calls[0].grad_enabled && !calls[0].has_memory);
        assert!(!calls[1].grad_enabled && !calls[1].has_memory && calls[1].batch == 1);
        assert!(calls[1].t_vals == vec![0.0] && calls[1].tau_vals == vec![0.0]);
        assert!(calls[2].grad_enabled && calls[2].has_memory);
        for (bi, slots) in calls[2].ctx_slots.iter().enumerate() {
            let gt_s0 = -0.8 + (bi * 5 + 1) as f32 * 0.05;
            let gt_s1 = -0.8 + (bi * 5 + 2) as f32 * 0.05;
            if bi == 0 {
                assert!((slots[0] - gt_s0).abs() < 1e-5);
                assert!((slots[1] - 1.0).abs() < 1e-4, "lane 0 pixel SF clamps 2.75 -> 1.0");
                assert_eq!(calls[2].act_slots[bi], vec![1, 1]);
            } else if bi == 1 || bi == 2 {
                // Interior done at k=0 resets pre-boundary slot 0 to RepeatFirst(gt_s1) and null action (4).
                assert!((slots[0] - gt_s1).abs() < 1e-5 && (slots[1] - gt_s1).abs() < 1e-5);
                assert_eq!(calls[2].act_slots[bi], vec![4, 1]);
            } else {
                // Left-padded lane 3 at k=0 stays GT and gets null action in slot 0.
                assert!((slots[0] - gt_s0).abs() < 1e-5 && (slots[1] - gt_s1).abs() < 1e-5);
                assert_eq!(calls[2].act_slots[bi], vec![4, 1]);
            }
        }
        // SF at k=2 sees detached incoming h_1: lane 0 live (1.0), lanes 1/2/3 zeroed (done/padded).
        assert!(!calls[3].grad_enabled && calls[3].has_memory && calls[3].batch == 4);
        assert_eq!(calls[3].mem_first_per_lane, vec![1.0, 0.0, 0.0, 0.0]);
        assert!(calls[4].grad_enabled && calls[4].has_memory);
        for (bi, slots) in calls[4].ctx_slots.iter().enumerate() {
            assert!((slots[1] - 1.0).abs() < 1e-4, "lane {bi} at k=2 self-forced to 1.0");
        }
        // Multi-step BPTT gradient strictly through h_0 -> h_1: live ONLY on lane 0, exact 0 on 1/2/3!
        let grads = tot_px.unwrap().backward().unwrap();
        let d_h0 = grads.get(&spy_px.step0_mem).expect("grad for step0_mem").to_vec::<f32>().unwrap();
        assert!(d_h0[0].is_finite() && d_h0[0].abs() > 0.0, "lane 0 must receive multi-step BPTT grad");
        assert_eq!(&d_h0[1..4], &[0.0, 0.0, 0.0], "done/padded lanes must receive zero BPTT grad");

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
            let spy_lat = mk_spy(lat_cfg.clone(), 1);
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
            assert!((lat_calls[2].ctx_slots[0][l - 1] - 2.75).abs() < 1e-3);
        }

        // 4. All lanes ineligible at k=0 -> zero extra no_grad forward even with self_forcing_prob = 1.0.
        let all_done_batch = make_batch(2, 4, 3, vec![0, 1, 0, 0, 2, 0], vec![1; 6]);
        let spy_skip = mk_spy(pixel_cfg.clone(), 2);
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
        assert_eq!(spy_skip.calls.lock().unwrap().len(), 2);

        // 5. Interior boundary isolation (`L = 3, bptt_steps = 3`): mutating pre-reset frames & actions
        //    leaves post-reset contexts, actions, and self-forced predictions bit-identical.
        let iso_cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            3,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_memory_channels(4);
        let mut b_a = make_batch(1, 6, 3, vec![0, 0, 1, 0, 0], vec![1; 5]);
        b_a.actions_discrete = vec![0, 1, 2, 3, 1];
        let mut b_b = b_a.clone();
        // Perturb all pre-reset frames (0..=2) and actions (0..=2); keep post-reset (3..=5, act 3..=4) identical.
        let plane = 3 * 8 * 8;
        for v in &mut b_b.frames[0..3 * plane] {
            *v = -0.99;
        }
        b_b.actions_discrete[0] = 3;
        b_b.actions_discrete[1] = 2;
        b_b.actions_discrete[2] = 0;
        let run_iso = |b: &SequenceBatch| {
            let s = mk_spy(iso_cfg.clone(), 1);
            compute_bptt_microbatch(
                &obj,
                &s,
                b,
                &iso_cfg,
                BpttOptions {
                    bptt_steps: 3,
                    has_rewards: false,
                    has_dones: false,
                    self_forcing_prob: 1.0,
                    device: Device::Cpu,
                },
                &mut Rng::seed(99),
            )
            .unwrap();
            s.calls.into_inner().unwrap()
        };
        let ca = run_iso(&b_a);
        let cb = run_iso(&b_b);
        // [0]=train(k=0), [1]=train(k=1, skipped SF due to done), [2]=SF(k=2), [3]=train(k=2).
        assert_eq!(ca.len(), 4);
        assert_eq!(cb.len(), 4);
        for idx in 1..4 {
            assert_eq!(
                ca[idx].ctx_slots, cb[idx].ctx_slots,
                "call {idx} post-reset context must be invariant"
            );
            assert_eq!(
                ca[idx].act_slots, cb[idx].act_slots,
                "call {idx} post-reset actions must be invariant"
            );
            assert_eq!(ca[idx].mem_first_per_lane, cb[idx].mem_first_per_lane);
        }
    }
}
