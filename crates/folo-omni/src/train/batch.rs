//! Sequence-batch unpacking (with per-frame `FrameBox` extraction), single-step & multi-step
//! autoregressive Self-Forcing context substitution, and truncated BPTT unrolling through
//! `SpatialMemoryCell` for [`super::OmniTrainer`].

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::{FrameBox, SequenceBatch};
use folo_world::{WorldActionConfig, WorldModel, apply_context_noise};

use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};
use crate::model::FoloOmniModel;
use crate::objective::{OmniLossTensors, OmniLossValues, OmniObjective};

/// Unpacked `(x1, context, action, reward, done, cur_boxes, next_boxes)` for one training step.
pub(super) struct UnpackedOmniStep {
    pub x1: Tensor,
    pub ctx: Tensor,
    pub act: Tensor,
    pub rew: Option<Tensor>,
    pub done: Option<Tensor>,
    pub cur_boxes: Option<Vec<Vec<FrameBox>>>,
    pub next_boxes: Option<Vec<Vec<FrameBox>>>,
}

/// Preceding-step context/action chain for `K`-step single-step Self-Forcing (`1 <= K <= context_len`).
pub(super) struct SelfForcingChain {
    pub init_ctx: Tensor,
    pub actions: Vec<Tensor>,
    pub masks: Vec<Vec<f32>>,
    pub reset_lanes: Vec<Vec<u32>>,
}

/// Per-microbatch options for [`compute_omni_bptt_microbatch`].
#[derive(Debug, Clone, Copy)]
pub(super) struct OmniBpttOptions {
    pub bptt_steps: usize,
    pub has_rewards: bool,
    pub has_dones: bool,
    pub use_boxes: bool,
    pub self_forcing_prob: f32,
    pub context_noise_std: f32,
    pub o2m_w: f32,
    pub device: Device,
}

/// Compute effective Self-Forcing probability at optimizer `step`.
pub(super) fn effective_self_forcing_prob(
    step: u64,
    warmup_iters: u64,
    target_prob: f32,
    ramp_epochs: u32,
    steps_per_epoch: u64,
) -> f32 {
    if target_prob <= 0.0 || step < warmup_iters {
        return 0.0;
    }
    if ramp_epochs == 0 {
        return target_prob;
    }
    let ramp_steps = (ramp_epochs as u64).saturating_mul(steps_per_epoch.max(1));
    let post_warmup = step.saturating_sub(warmup_iters);
    if post_warmup >= ramp_steps {
        return target_prob;
    }
    let frac = (post_warmup as f64) / (ramp_steps as f64);
    ((target_prob as f64) * frac) as f32
}

type BatchFrameBoxes = Vec<Vec<FrameBox>>;

/// Extract per-sample `(cur_boxes, next_boxes)` at frame slots `(offset + L - 1, offset + L)` when
/// `use_boxes` is true and `batch.frame_boxes` is present.
fn extract_step_boxes(
    batch: &SequenceBatch,
    b: usize,
    l: usize,
    offset: usize,
    use_boxes: bool,
) -> Result<(Option<BatchFrameBoxes>, Option<BatchFrameBoxes>)> {
    if !use_boxes {
        return Ok((None, None));
    }
    let Some(ref fb) = batch.frame_boxes else {
        return Ok((None, None));
    };
    if fb.len() != b {
        return Err(OmniError::Invalid(format!(
            "SequenceBatch frame_boxes batch len {} != batch size {b}",
            fb.len()
        )));
    }
    let cur_slot = offset + l - 1;
    let next_slot = offset + l;
    let mut cur = Vec::with_capacity(b);
    let mut next = Vec::with_capacity(b);
    for (bi, ep_slots) in fb.iter().enumerate() {
        if next_slot >= ep_slots.len() {
            return Err(OmniError::Invalid(format!(
                "SequenceBatch frame_boxes[{bi}] has {} slots, need > {next_slot}",
                ep_slots.len()
            )));
        }
        cur.push(ep_slots[cur_slot].clone());
        next.push(ep_slots[next_slot].clone());
    }
    Ok((Some(cur), Some(next)))
}

/// Unpack the target transition starting at `prefix_offset` (and optional preceding Self-Forcing
/// chain when `want_sf` is true) from `batch`.
#[allow(clippy::too_many_arguments)]
pub(super) fn unpack_omni_batch(
    batch: &SequenceBatch,
    cfg: &OmniModelConfig,
    prefix_offset: usize,
    has_rewards: bool,
    has_dones: bool,
    use_boxes: bool,
    want_sf: bool,
    device: Device,
) -> Result<(UnpackedOmniStep, Option<SelfForcingChain>)> {
    let [b, t, c, h, w] = batch.shape;
    let l = cfg.context_len;
    let c_z = cfg.latent_channels;
    if c != c_z || t < prefix_offset + l + 1 {
        return Err(OmniError::Invalid(format!(
            "SequenceBatch shape {:?} incompatible with latent_channels={c_z}, context_len={l}, prefix_offset={prefix_offset}",
            batch.shape
        )));
    }
    if batch.frames.is_empty() {
        return Err(OmniError::Invalid("OmniTrainer requires float frames (`u8_frames = false`)".into()));
    }

    let offset = prefix_offset;
    let steps = t - 1;
    let frame_elems = c_z * h * w;
    let ctx_elems = l * frame_elems;
    let act_step = offset + l - 1;

    let sf_steps = if want_sf { offset.min(l) } else { 0 };
    let isolate_boundaries = sf_steps > 1;
    let target_ep_starts = if isolate_boundaries {
        interior_ep_start_slots(batch, b, l, steps, offset)
    } else {
        vec![0usize; b]
    };

    let mut ctx_buf = Vec::with_capacity(b * ctx_elems);
    let mut x1_buf = Vec::with_capacity(b * frame_elems);
    for (bi, &ep_start) in target_ep_starts.iter().enumerate() {
        let base = bi * t * frame_elems + offset * frame_elems;
        push_context_frames(&batch.frames, base, ep_start, frame_elems, ctx_elems, &mut ctx_buf);
        let x1_off = base + ctx_elems;
        x1_buf.extend_from_slice(&batch.frames[x1_off..x1_off + frame_elems]);
    }

    let mut ctx = Tensor::from_vec(ctx_buf, [b, c_z * l, h, w])?;
    let mut x1 = Tensor::from_vec(x1_buf, [b, c_z, h, w])?;
    let mut act = pack_action_window(batch, &cfg.action, b, l, steps, offset, &target_ep_starts, true)?;
    let (cur_boxes, next_boxes) = extract_step_boxes(batch, b, l, offset, use_boxes)?;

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

    let sf_chain = if sf_steps >= 1 {
        let start_off = offset - sf_steps;
        let mut masks = vec![vec![0.0f32; b]; sf_steps];
        let mut reset_lanes = vec![Vec::new(); sf_steps];
        let mut any_valid = false;
        let mut lane_valid = vec![true; b];
        for k in (0..sf_steps).rev() {
            let step_idx = start_off + k + l - 1;
            for bi in 0..b {
                let idx = bi * steps + step_idx;
                let step_ok = batch.step_mask.get(idx).copied().unwrap_or(1) != 0;
                let not_done =
                    (!has_dones && !isolate_boundaries) || batch.dones.get(idx).copied().unwrap_or(0) == 0;
                if isolate_boundaries && !not_done {
                    reset_lanes[k].push(bi as u32);
                }
                if !(step_ok && not_done) {
                    lane_valid[bi] = false;
                }
                if lane_valid[bi] {
                    masks[k][bi] = 1.0f32;
                    any_valid = true;
                }
            }
        }
        if any_valid {
            let init_ep_starts = if isolate_boundaries {
                interior_ep_start_slots(batch, b, l, steps, start_off)
            } else {
                vec![0usize; b]
            };
            let mut init_buf = Vec::with_capacity(b * ctx_elems);
            for (bi, &ep_start) in init_ep_starts.iter().enumerate() {
                let base = bi * t * frame_elems + start_off * frame_elems;
                push_context_frames(&batch.frames, base, ep_start, frame_elems, ctx_elems, &mut init_buf);
            }
            let mut init_ctx = Tensor::from_vec(init_buf, [b, c_z * l, h, w])?;
            if !device.is_cpu() {
                init_ctx = init_ctx.to_device(device)?;
            }
            let mut actions = Vec::with_capacity(sf_steps);
            for k in 0..sf_steps {
                let step_ep_starts = if isolate_boundaries {
                    interior_ep_start_slots(batch, b, l, steps, start_off + k)
                } else {
                    vec![0usize; b]
                };
                let mut a_k = pack_action_window(
                    batch,
                    &cfg.action,
                    b,
                    l,
                    steps,
                    start_off + k,
                    &step_ep_starts,
                    false,
                )?;
                if !device.is_cpu() {
                    a_k = a_k.to_device(device)?;
                }
                actions.push(a_k);
            }
            Some(SelfForcingChain { init_ctx, actions, masks, reset_lanes })
        } else {
            None
        }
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

    Ok((UnpackedOmniStep { x1, ctx, act, rew, done, cur_boxes, next_boxes }, sf_chain))
}

/// Roll out `chain` (`1..=L` detached `no_grad` 1-step `t = 0` predictions) and substitute the
/// final `K` context slots of `gt_ctx` for eligible samples.
pub(super) fn apply_self_forcing(
    model: &FoloOmniModel,
    gt_ctx: &Tensor,
    chain: &SelfForcingChain,
    amp: bool,
    rng: &mut Rng,
) -> Result<Tensor> {
    let (b, cc, h, w) = gt_ctx.dims4()?;
    let cfg = model.config();
    let l = cfg.context_len;
    let c_z = cfg.latent_channels;
    let k_steps = chain.actions.len();
    debug_assert_eq!(cc, c_z * l);
    let device = gt_ctx.device();

    let _ng = no_grad();
    let mut cur_ctx = chain.init_ctx.clone();

    if k_steps == 1 {
        let t_zero = Tensor::zeros_with([b], DType::F32, device)?;
        let tau_zero = Tensor::zeros_with([b], DType::F32, device)?;
        let z0 = Tensor::randn_on([b, c_z, h, w], 0.0, 1.0, DType::F32, device, rng)?;
        let pred = {
            let _amp = amp.then(folo_core::autocast);
            model.predict_velocity(&z0, &cur_ctx, &t_zero, &tau_zero, &chain.actions[0])?
        };
        let v_f32 = if pred.velocity.dtype() == DType::F32 {
            pred.velocity
        } else {
            pred.velocity.to_dtype(DType::F32)?
        };
        let x_self = if cfg.latent_space { z0.add(&v_f32)? } else { z0.add(&v_f32)?.clamp(-1.0, 1.0)? };
        let gt_frame = gt_ctx.narrow(1, c_z * (l - 1), c_z)?;
        let mask_cpu = Tensor::from_slice(&chain.masks[0], [b, 1, 1, 1])?;
        let mask_4d = if device.is_cpu() { mask_cpu } else { mask_cpu.to_device(device)? };
        let keep_gt = mask_4d.rsub_scalar(1.0)?;
        let next_frame = x_self.mul(&mask_4d)?.add(&gt_frame.mul(&keep_gt)?)?;

        return if l == 1 {
            Ok(next_frame)
        } else {
            let tail = cur_ctx.narrow(1, c_z, c_z * (l - 1))?;
            Ok(Tensor::cat(&[tail, next_frame], 1)?)
        };
    }

    for step in 0..k_steps {
        let gt_slot = l - k_steps + step;
        let gt_frame = gt_ctx.narrow(1, c_z * gt_slot, c_z)?;
        let gt_f32 = if gt_frame.dtype() == DType::F32 { gt_frame } else { gt_frame.to_dtype(DType::F32)? };
        let selected_lanes: Vec<u32> = chain.masks[step]
            .iter()
            .enumerate()
            .filter_map(|(bi, &m)| (m > 0.0).then_some(bi as u32))
            .collect();

        let next_frame = if selected_lanes.is_empty() {
            gt_f32
        } else {
            let k_sel = selected_lanes.len();
            let all_selected = k_sel == b;
            let (in_ctx, in_act) = if all_selected {
                (cur_ctx.clone(), chain.actions[step].clone())
            } else {
                let sel_cpu = Tensor::from_slice(&selected_lanes, [k_sel])?;
                let sel_idx = if device.is_cpu() { sel_cpu } else { sel_cpu.to_device(device)? };
                (cur_ctx.index_select(0, &sel_idx)?, chain.actions[step].index_select(0, &sel_idx)?)
            };
            let t_zero = Tensor::zeros_with([k_sel], DType::F32, device)?;
            let tau_zero = Tensor::zeros_with([k_sel], DType::F32, device)?;
            let z0 = Tensor::randn_on([k_sel, c_z, h, w], 0.0, 1.0, DType::F32, device, rng)?;
            let pred = {
                let _amp = amp.then(folo_core::autocast);
                model.predict_velocity(&z0, &in_ctx, &t_zero, &tau_zero, &in_act)?
            };
            let v_f32 = if pred.velocity.dtype() == DType::F32 {
                pred.velocity
            } else {
                pred.velocity.to_dtype(DType::F32)?
            };
            let x_self = if cfg.latent_space { z0.add(&v_f32)? } else { z0.add(&v_f32)?.clamp(-1.0, 1.0)? };

            if all_selected {
                x_self
            } else {
                let mut merge: Vec<u32> = (0..b as u32).collect();
                for (pos, &lane) in selected_lanes.iter().enumerate() {
                    merge[lane as usize] = (b + pos) as u32;
                }
                let merge_cpu = Tensor::from_slice(&merge, [b])?;
                let merge_idx = if device.is_cpu() { merge_cpu } else { merge_cpu.to_device(device)? };
                Tensor::cat(&[gt_f32, x_self], 0)?.index_select(0, &merge_idx)?
            }
        };

        let tail = cur_ctx.narrow(1, c_z, c_z * (l - 1))?;
        let shifted = Tensor::cat(&[tail, next_frame.clone()], 1)?;
        let rst = &chain.reset_lanes[step];
        cur_ctx = if rst.is_empty() {
            shifted
        } else if rst.len() == b {
            Tensor::cat(&vec![next_frame; l], 1)?
        } else {
            let rst_cpu = Tensor::from_slice(rst, [rst.len()])?;
            let rst_idx = if device.is_cpu() { rst_cpu } else { rst_cpu.to_device(device)? };
            let rst_frame = next_frame.index_select(0, &rst_idx)?;
            let rst_rows = Tensor::cat(&vec![rst_frame; l], 1)?;
            let mut merge: Vec<u32> = (0..b as u32).collect();
            for (pos, &lane) in rst.iter().enumerate() {
                merge[lane as usize] = (b + pos) as u32;
            }
            let merge_cpu = Tensor::from_slice(&merge, [b])?;
            let merge_idx = if device.is_cpu() { merge_cpu } else { merge_cpu.to_device(device)? };
            Tensor::cat(&[shifted, rst_rows], 0)?.index_select(0, &merge_idx)?
        };
    }

    Ok(cur_ctx)
}

/// Unpack a single step `step_offset` (`0..bptt_steps`) from `batch` with interior-boundary isolation.
fn unpack_bptt_step(
    batch: &SequenceBatch,
    step_offset: usize,
    cfg: &OmniModelConfig,
    has_rewards: bool,
    has_dones: bool,
    use_boxes: bool,
    device: Device,
) -> Result<UnpackedOmniStep> {
    let [b, t, c, h, w] = batch.shape;
    let l = cfg.context_len;
    let c_z = cfg.latent_channels;
    if c != c_z || t < l + step_offset + 1 {
        return Err(OmniError::Invalid(format!(
            "SequenceBatch shape {:?} incompatible with latent_channels={c_z}, context_len={l}, step_offset={step_offset}",
            batch.shape
        )));
    }
    if batch.frames.is_empty() {
        return Err(OmniError::Invalid("OmniTrainer requires float frames (`u8_frames = false`)".into()));
    }

    let frame_elems = c_z * h * w;
    let ctx_elems = l * frame_elems;
    let steps = t - 1;
    let act_step = step_offset + l - 1;
    let ep_starts = interior_ep_start_slots(batch, b, l, steps, step_offset);

    let mut ctx_buf = Vec::with_capacity(b * ctx_elems);
    let mut x1_buf = Vec::with_capacity(b * frame_elems);
    for (bi, &ep_start) in ep_starts.iter().enumerate() {
        let base = bi * t * frame_elems + step_offset * frame_elems;
        push_context_frames(&batch.frames, base, ep_start, frame_elems, ctx_elems, &mut ctx_buf);
        let x1_off = base + ctx_elems;
        x1_buf.extend_from_slice(&batch.frames[x1_off..x1_off + frame_elems]);
    }

    let mut ctx = Tensor::from_vec(ctx_buf, [b, c_z * l, h, w])?;
    let mut x1 = Tensor::from_vec(x1_buf, [b, c_z, h, w])?;
    let mut act = pack_action_window(batch, &cfg.action, b, l, steps, step_offset, &ep_starts, true)?;
    let (cur_boxes, next_boxes) = extract_step_boxes(batch, b, l, step_offset, use_boxes)?;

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

    Ok(UnpackedOmniStep { x1, ctx, act, rew, done, cur_boxes, next_boxes })
}

/// Unroll `opts.bptt_steps` consecutive steps over `batch`, threading `SpatialMemoryCell`'s
/// recurrent state through autograd, applying optional per-lane BPTT Self-Forcing and Diffusion
/// Forcing, and averaging all multi-task loss terms across steps with a single final scalar download.
pub(super) fn compute_omni_bptt_microbatch(
    objective: &OmniObjective,
    model: &FoloOmniModel,
    teacher: Option<&FoloOmniModel>,
    batch: &SequenceBatch,
    opts: OmniBpttOptions,
    rng: &mut Rng,
) -> Result<(Option<Tensor>, OmniLossValues, bool)> {
    let bptt_steps = opts.bptt_steps;
    let device = opts.device;
    let mcfg = model.config();
    let [b, t, _, _, _] = batch.shape;
    let need_t = mcfg.context_len + bptt_steps;
    if t < need_t {
        return Err(OmniError::Invalid(format!(
            "SequenceBatch temporal length {t} < context_len ({}) + bptt_steps ({bptt_steps}) = {need_t}",
            mcfg.context_len
        )));
    }

    let steps = t - 1;
    let sf_active = opts.self_forcing_prob > 0.0;
    let mut h: Option<Tensor> = None;
    let mut prev_step: Option<(Tensor, Tensor, Option<Tensor>)> = None;
    let mut prev_has_sf = false;

    let mut total_tensor: Option<Tensor> = None;
    let mut sum_flow: Option<Tensor> = None;
    let mut sum_perc: Option<Tensor> = None;
    let mut sum_det: Option<Tensor> = None;
    let mut sum_ff: Option<Tensor> = None;
    let mut sum_fd: Option<Tensor> = None;
    let mut sum_td: Option<Tensor> = None;
    let mut sum_sc: Option<Tensor> = None;
    let mut sum_rew: Option<Tensor> = None;
    let mut sum_done: Option<Tensor> = None;

    for k in 0..bptt_steps {
        let mut step_data =
            unpack_bptt_step(batch, k, mcfg, opts.has_rewards, opts.has_dones, opts.use_boxes, device)?;

        if let Some((prev_ctx, prev_act, prev_h_in)) = prev_step.take() {
            let prev_act_step = (k - 1) + mcfg.context_len - 1;
            let (selected_lanes, boundary_lanes) = select_bptt_sf_and_boundary_lanes(
                batch,
                b,
                steps,
                prev_act_step,
                opts.self_forcing_prob,
                rng,
            );
            if !selected_lanes.is_empty() || prev_has_sf {
                step_data.ctx = apply_bptt_self_forcing(
                    model,
                    &step_data.ctx,
                    &prev_ctx,
                    &prev_act,
                    prev_h_in.as_ref(),
                    &selected_lanes,
                    &boundary_lanes,
                    rng,
                )?;
                if !selected_lanes.is_empty() {
                    prev_has_sf = true;
                } else if boundary_lanes.len() == b {
                    prev_has_sf = false;
                }
            }
        }

        let h_in_detached =
            if sf_active && k + 1 < bptt_steps { h.as_ref().map(Tensor::detach) } else { None };
        let ctx_in = if opts.context_noise_std > 0.0 {
            apply_context_noise(
                &step_data.ctx,
                mcfg.context_len,
                mcfg.latent_channels,
                opts.context_noise_std,
                mcfg.latent_space,
                rng,
            )?
        } else {
            step_data.ctx.clone()
        };

        let (lt, h_next) = objective.compute_joint_step_tensors(
            model,
            teacher,
            &step_data.x1,
            &ctx_in,
            &step_data.act,
            step_data.rew.as_ref(),
            step_data.done.as_ref(),
            step_data.cur_boxes.as_deref(),
            step_data.next_boxes.as_deref(),
            h.as_ref(),
            opts.o2m_w,
            rng,
        )?;

        if sf_active && k + 1 < bptt_steps {
            prev_step = Some((step_data.ctx, step_data.act, h_in_detached));
        }

        h = if k + 1 < bptt_steps {
            match h_next {
                Some(h_cur) => {
                    Some(mask_boundary_lanes(h_cur, batch, b, steps, k + mcfg.context_len - 1, device)?)
                }
                None => None,
            }
        } else {
            h_next
        };

        with_autocast(false, || -> Result<()> {
            let acc_opt = |dst: &mut Option<Tensor>, src: Option<Tensor>| -> Result<()> {
                if let Some(s) = src {
                    let sd = s.detach();
                    *dst = Some(match dst.take() {
                        Some(prev) => prev.add(&sd)?,
                        None => sd,
                    });
                }
                Ok(())
            };
            acc_opt(&mut sum_flow, lt.flow)?;
            acc_opt(&mut sum_perc, lt.perceptual)?;
            acc_opt(&mut sum_det, lt.det)?;
            acc_opt(&mut sum_ff, lt.future_feat)?;
            acc_opt(&mut sum_fd, lt.future_det)?;
            acc_opt(&mut sum_td, lt.temporal_det)?;
            acc_opt(&mut sum_sc, lt.shortcut)?;
            acc_opt(&mut sum_rew, lt.reward)?;
            acc_opt(&mut sum_done, lt.done)?;
            total_tensor = Some(match total_tensor.take() {
                Some(prev) => prev.add(&lt.total)?,
                None => lt.total,
            });
            Ok(())
        })?;
    }

    let inv_k = 1.0f32 / (bptt_steps as f32);
    let (avg_tot, packed) = with_autocast(false, || -> Result<(Tensor, OmniLossTensors)> {
        let scale = |t: Option<Tensor>| -> Result<Option<Tensor>> {
            match t {
                Some(v) if bptt_steps > 1 => Ok(Some(v.mul_scalar(inv_k)?)),
                other => Ok(other),
            }
        };
        let tot = total_tensor.expect("bptt_steps >= 1");
        let avg_tot = if bptt_steps > 1 { tot.mul_scalar(inv_k)? } else { tot };
        let packed = OmniLossTensors {
            total: avg_tot.clone(),
            flow: scale(sum_flow)?,
            perceptual: scale(sum_perc)?,
            det: scale(sum_det)?,
            future_feat: scale(sum_ff)?,
            future_det: scale(sum_fd)?,
            temporal_det: scale(sum_td)?,
            shortcut: scale(sum_sc)?,
            reward: scale(sum_rew)?,
            done: scale(sum_done)?,
            temporal_prior: None,
        };
        Ok((avg_tot, packed))
    })?;

    let values = packed.download_values(device)?;
    if !values.is_finite() {
        return Ok((None, values, false));
    }
    Ok((Some(avg_tot), values, true))
}

fn select_bptt_sf_and_boundary_lanes(
    batch: &SequenceBatch,
    b: usize,
    steps: usize,
    prev_act_step: usize,
    self_forcing_prob: f32,
    rng: &mut Rng,
) -> (Vec<u32>, Vec<u32>) {
    let has_step_mask = batch.step_mask.len() >= b * steps;
    let has_dones = batch.dones.len() >= b * steps;
    let mut selected = Vec::new();
    let mut boundaries = Vec::new();
    for bi in 0..b {
        let prev_idx = bi * steps + prev_act_step;
        let step_ok = !has_step_mask || batch.step_mask[prev_idx] != 0;
        let not_done = !has_dones || batch.dones[prev_idx] == 0;
        if !(step_ok && not_done) {
            boundaries.push(bi as u32);
        } else if self_forcing_prob >= 1.0 || rng.next_f32() < self_forcing_prob {
            selected.push(bi as u32);
        }
    }
    (selected, boundaries)
}

#[allow(clippy::too_many_arguments)]
fn apply_bptt_self_forcing(
    model: &FoloOmniModel,
    gt_ctx: &Tensor,
    prev_ctx: &Tensor,
    prev_act: &Tensor,
    prev_h_in: Option<&Tensor>,
    selected_lanes: &[u32],
    boundary_lanes: &[u32],
    rng: &mut Rng,
) -> Result<Tensor> {
    let (b, cc, h, w) = gt_ctx.dims4()?;
    let k_sel = selected_lanes.len();
    let cfg = model.config();
    let l = cfg.context_len;
    let c_z = cfg.latent_channels;
    debug_assert_eq!(cc, c_z * l);
    let device = gt_ctx.device();

    let _ng = no_grad();
    let next_last = if k_sel == 0 {
        with_autocast(false, || -> Result<Tensor> {
            let gt_last = gt_ctx.narrow(1, c_z * (l - 1), c_z)?;
            Ok(if gt_last.dtype() == DType::F32 { gt_last } else { gt_last.to_dtype(DType::F32)? })
        })?
    } else {
        let all_selected = k_sel == b;
        let (in_ctx, in_act, in_h) = if all_selected {
            (prev_ctx.clone(), prev_act.clone(), prev_h_in.cloned())
        } else {
            let sel_cpu = Tensor::from_slice(selected_lanes, [k_sel])?;
            let sel_idx = if device.is_cpu() { sel_cpu } else { sel_cpu.to_device(device)? };
            (
                prev_ctx.index_select(0, &sel_idx)?,
                prev_act.index_select(0, &sel_idx)?,
                prev_h_in.map(|hm| hm.index_select(0, &sel_idx)).transpose()?,
            )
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
            let x_self = if cfg.latent_space { z0.add(&v_f32)? } else { z0.add(&v_f32)?.clamp(-1.0, 1.0)? };

            if all_selected {
                Ok(x_self)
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
                Ok(Tensor::cat(&[gt_last_f32, x_self], 0)?.index_select(0, &merge_idx)?)
            }
        })?
    };

    with_autocast(false, || -> Result<Tensor> {
        if l == 1 {
            return Ok(next_last);
        }
        // Carry forward the previous step's mixed context (shifting out slot 0 and appending the
        // new frame) so consecutive self-forced steps truly chain, while restoring clean ground-truth
        // context on episode boundaries (`dones != 0` or `step_mask == 0`).
        let prev_tail = prev_ctx.narrow(1, c_z, c_z * (l - 1))?;
        let prev_tail_f32 =
            if prev_tail.dtype() == DType::F32 { prev_tail } else { prev_tail.to_dtype(DType::F32)? };
        let shifted = Tensor::cat(&[prev_tail_f32, next_last], 1)?;

        if boundary_lanes.is_empty() {
            Ok(shifted)
        } else if boundary_lanes.len() == b {
            Ok(if gt_ctx.dtype() == DType::F32 { gt_ctx.clone() } else { gt_ctx.to_dtype(DType::F32)? })
        } else {
            let gt_f32 =
                if gt_ctx.dtype() == DType::F32 { gt_ctx.clone() } else { gt_ctx.to_dtype(DType::F32)? };
            let bnd_cpu = Tensor::from_slice(boundary_lanes, [boundary_lanes.len()])?;
            let bnd_idx = if device.is_cpu() { bnd_cpu } else { bnd_cpu.to_device(device)? };
            let bnd_gt = gt_f32.index_select(0, &bnd_idx)?;
            let mut merge: Vec<u32> = (0..b as u32).collect();
            for (pos, &lane) in boundary_lanes.iter().enumerate() {
                merge[lane as usize] = (b + pos) as u32;
            }
            let merge_cpu = Tensor::from_slice(&merge, [b])?;
            let merge_idx = if device.is_cpu() { merge_cpu } else { merge_cpu.to_device(device)? };
            Ok(Tensor::cat(&[shifted, bnd_gt], 0)?.index_select(0, &merge_idx)?)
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

fn interior_ep_start_slots(
    batch: &SequenceBatch,
    b: usize,
    l: usize,
    steps: usize,
    offset: usize,
) -> Vec<usize> {
    let mut ep_starts = vec![0usize; b];
    if l > 1 && batch.dones.len() >= b * steps {
        for (bi, start_slot) in ep_starts.iter_mut().enumerate() {
            let mut s0 = 0usize;
            for slot in 0..(l - 1) {
                if batch.dones[bi * steps + offset + slot] != 0 {
                    s0 = slot + 1;
                }
            }
            *start_slot = s0;
        }
    }
    ep_starts
}

fn push_context_frames(
    frames: &[f32],
    base: usize,
    ep_start: usize,
    frame_elems: usize,
    ctx_elems: usize,
    dst: &mut Vec<f32>,
) {
    if ep_start == 0 {
        dst.extend_from_slice(&frames[base..base + ctx_elems]);
    } else {
        let first_off = base + ep_start * frame_elems;
        let first_frame = &frames[first_off..first_off + frame_elems];
        for _ in 0..ep_start {
            dst.extend_from_slice(first_frame);
        }
        dst.extend_from_slice(&frames[first_off..base + ctx_elems]);
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_action_window(
    batch: &SequenceBatch,
    action_cfg: &WorldActionConfig,
    b: usize,
    l: usize,
    steps: usize,
    offset: usize,
    ep_start_slots: &[usize],
    force_last_valid: bool,
) -> Result<Tensor> {
    match *action_cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let null_idx = num_actions as u32;
            let mut a = Vec::with_capacity(b * l);
            for (bi, &ep_start) in ep_start_slots.iter().enumerate() {
                for slot in 0..l {
                    let idx = bi * steps + offset + slot;
                    let valid = slot >= ep_start
                        && ((force_last_valid && slot + 1 == l)
                            || batch.step_mask.get(idx).copied().unwrap_or(1) != 0);
                    a.push(if valid { batch.actions_discrete[idx] } else { null_idx });
                }
            }
            Ok(Tensor::from_vec(a, [b, l])?)
        }
        WorldActionConfig::Continuous { dim } => {
            let mut a = Vec::with_capacity(b * l * (dim + 1));
            for (bi, &ep_start) in ep_start_slots.iter().enumerate() {
                for slot in 0..l {
                    let idx = bi * steps + offset + slot;
                    let valid = slot >= ep_start
                        && ((force_last_valid && slot + 1 == l)
                            || batch.step_mask.get(idx).copied().unwrap_or(1) != 0);
                    if valid {
                        let off = idx * dim;
                        a.extend_from_slice(&batch.actions_continuous[off..off + dim]);
                        a.push(1.0);
                    } else {
                        a.extend(std::iter::repeat_n(0.0f32, dim + 1));
                    }
                }
            }
            Ok(Tensor::from_vec(a, [b, l, dim + 1])?)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::OmniScale;

    #[test]
    fn bptt_self_forcing_chains_prev_ctx_and_resets_on_episode_boundary() {
        let mcfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            2,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_reward_done(false);
        let model = FoloOmniModel::new(mcfg, &mut Rng::seed(1)).unwrap();

        // Batch B=2, L=2, C=3, 32x32:
        // prev_ctx slot 1 has distinctive self-forced marker (+0.75) for both lanes,
        // gt_ctx has -0.5 in slot 0 and -0.25 in slot 1.
        let prev_slot0 = Tensor::full([2, 3, 32, 32], 0.1);
        let prev_slot1 = Tensor::full([2, 3, 32, 32], 0.75);
        let prev_ctx = Tensor::cat(&[prev_slot0, prev_slot1], 1).unwrap();
        let gt_slot0 = Tensor::full([2, 3, 32, 32], -0.5);
        let gt_slot1 = Tensor::full([2, 3, 32, 32], -0.25);
        let gt_ctx = Tensor::cat(&[gt_slot0, gt_slot1], 1).unwrap();
        let prev_act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();

        // Lane 0 is selected for self-forcing; lane 1 crosses an episode boundary (done != 0).
        let out = apply_bptt_self_forcing(
            &model,
            &gt_ctx,
            &prev_ctx,
            &prev_act,
            None,
            &[0],
            &[1],
            &mut Rng::seed(9),
        )
        .unwrap();

        let lane0_slot0 = out.narrow(0, 0, 1).unwrap().narrow(1, 0, 3).unwrap().to_vec::<f32>().unwrap();
        assert!(
            lane0_slot0.iter().all(|&v| (v - 0.75).abs() < 1e-6),
            "non-boundary lane 0 must carry forward prev_ctx slot 1 into slot 0"
        );
        let lane1_slot0 = out.narrow(0, 1, 1).unwrap().narrow(1, 0, 3).unwrap().to_vec::<f32>().unwrap();
        let lane1_slot1 = out.narrow(0, 1, 1).unwrap().narrow(1, 3, 3).unwrap().to_vec::<f32>().unwrap();
        assert!(
            lane1_slot0.iter().all(|&v| (v - (-0.5)).abs() < 1e-6)
                && lane1_slot1.iter().all(|&v| (v - (-0.25)).abs() < 1e-6),
            "episode-boundary lane 1 must restore clean gt_ctx"
        );
    }
}
