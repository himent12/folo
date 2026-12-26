//! Sequence-batch unpacking (with per-frame `FrameBox` extraction), single-step & multi-step
//! autoregressive Self-Forcing context substitution, and truncated BPTT unrolling.

mod bptt;
mod occlusion;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::{FrameBox, SequenceBatch};
use folo_world::WorldActionConfig;

use super::teacher::SlotLabels;
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result, ensure_omni};
use crate::model::{FoloOmniModel, OmniPerceptionContext, OmniVelocityOpts};
use crate::objective::apply_current_action_dropout;

pub(super) use bptt::{OmniBpttOptions, compute_omni_bptt_microbatch};

pub(in crate::train) const U8_TO_NEG_ONE_LUT: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = i as f32 * (2.0 / 255.0) - 1.0;
        i += 1;
    }
    t[255] = 1.0;
    t
};

#[inline]
pub(super) fn move_to(t: Tensor, device: Device) -> Result<Tensor> {
    Ok(if t.device() == device { t } else { t.to_device(device)? })
}

#[inline]
pub(super) fn u32_idx_on(vals: &[u32], device: Device) -> Result<Tensor> {
    move_to(Tensor::from_slice(vals, [vals.len()])?, device)
}

fn u8_pixels_to_neg_one_tensor(pixels_u8: Vec<u8>, shape: [usize; 4], device: Device) -> Result<Tensor> {
    if device.is_cpu() {
        let scaled: Vec<f32> = pixels_u8.into_iter().map(|v| U8_TO_NEG_ONE_LUT[v as usize]).collect();
        return Ok(Tensor::from_vec(scaled, shape)?);
    }
    let _ng = no_grad();
    with_autocast(false, || -> Result<Tensor> {
        let u8_dev = Tensor::from_vec(pixels_u8, shape)?.to_device(device)?;
        Ok(u8_dev.u8_to_float_scale(2.0 / 255.0, DType::F32)?.sub_scalar(1.0)?)
    })
}

pub(super) fn merge_rows_at_lanes(
    base: Tensor,
    updates: Tensor,
    lanes: &[u32],
    batch: usize,
    device: Device,
) -> Result<Tensor> {
    let mut merge: Vec<u32> = (0..batch as u32).collect();
    for (pos, &lane) in lanes.iter().enumerate() {
        merge[lane as usize] = (batch + pos) as u32;
    }
    Ok(Tensor::cat(&[base, updates], 0)?.index_select(0, &u32_idx_on(&merge, device)?)?)
}

fn step_x_self(z0: &Tensor, vel: Tensor, latent_space: bool) -> Result<Tensor> {
    let v_f32 = if vel.dtype() == DType::F32 { vel } else { vel.to_dtype(DType::F32)? };
    let x = z0.add(&v_f32)?;
    Ok(if latent_space { x } else { x.clamp(-1.0, 1.0)? })
}

/// Integrate `ode_steps >= 1` stochastic Euler steps from `z0 ~ N(0, I)` at `t = 0` to `t = 1`.
///
/// When `ode_steps == 1`, executes the exact single `t = 0` step `x_self = z0 + v(z0, 0)` for
/// bit-identical legacy parity. When `ode_steps >= 2`, hoists perception context extraction once
/// outside the Euler loop and integrates `dt = 1 / ode_steps` across `t_s = s / ode_steps` so
/// multimodal branches commit cleanly instead of collapsing to the `t = 0` conditional mean.
#[allow(clippy::too_many_arguments)]
pub(super) fn integrate_self_forcing_euler(
    model: &FoloOmniModel,
    z0: &Tensor,
    ctx: &Tensor,
    action: &Tensor,
    memory: Option<&Tensor>,
    pctx: Option<&OmniPerceptionContext>,
    ode_steps: usize,
    latent_space: bool,
    amp: bool,
) -> Result<Tensor> {
    let b = z0.dims4()?.0;
    let device = z0.device();
    let no_aux = OmniVelocityOpts { emit_future: false, compute_reward_done: false };
    let tau_zero = Tensor::zeros_with([b], DType::F32, device)?;
    if ode_steps <= 1 {
        let t_zero = Tensor::zeros_with([b], DType::F32, device)?;
        let pred = with_autocast(amp, || {
            model.predict_velocity_omni_opts(z0, ctx, &t_zero, &tau_zero, action, memory, pctx, no_aux)
        })?;
        return with_autocast(false, || step_x_self(z0, pred.velocity, latent_space));
    }
    let owned_pctx = if pctx.is_none() && model.object_prior.is_some() {
        Some(with_autocast(amp, || model.extract_perception_context(ctx))?)
    } else {
        None
    };
    let active_pctx = pctx.or(owned_pctx.as_ref());
    let dt = 1.0f32 / (ode_steps as f32);
    let mut x = z0.clone();
    for s in 0..ode_steps {
        let t_val = (s as f64) / (ode_steps as f64);
        let t_cur = Tensor::full_with([b], t_val, DType::F32, device)?;
        let pred = with_autocast(amp, || {
            model.predict_velocity_omni_opts(&x, ctx, &t_cur, &tau_zero, action, memory, active_pctx, no_aux)
        })?;
        x = with_autocast(false, || -> Result<Tensor> {
            let v_f32 = if pred.velocity.dtype() == DType::F32 {
                pred.velocity
            } else {
                pred.velocity.to_dtype(DType::F32)?
            };
            Ok(x.add(&v_f32.mul_scalar(dt)?)?)
        })?;
    }
    with_autocast(false, || Ok(if latent_space { x } else { x.clamp(-1.0, 1.0)? }))
}

/// Manual BPTT batches can carry RGB bytes. Convert just the pixels once and
/// borrow the actions, boxes and masks from the original batch.
pub(super) fn bptt_frames<'a>(
    batch: &'a SequenceBatch,
    cfg: &OmniModelConfig,
) -> Result<std::borrow::Cow<'a, [f32]>> {
    if !batch.frames.is_empty() || batch.frames_u8.is_empty() {
        return Ok(std::borrow::Cow::Borrowed(&batch.frames));
    }
    ensure_omni!(
        !cfg.latent_space && cfg.latent_channels == 3,
        "OmniTrainer u8_frames requires pixel-space 3-channel RGB batches (got latent_space={}, latent_channels={})",
        cfg.latent_space,
        cfg.latent_channels
    );
    Ok(std::borrow::Cow::Owned(batch.frames_u8.iter().map(|&v| U8_TO_NEG_ONE_LUT[v as usize]).collect()))
}

pub(super) struct UnpackedOmniStep {
    pub x1: Tensor,
    pub ctx: Tensor,
    pub act: Tensor,
    pub rew: Option<Tensor>,
    pub done: Option<Tensor>,
    pub current: SlotLabels,
    pub next: SlotLabels,
}

pub(super) struct SelfForcingChain {
    pub init_ctx: Tensor,
    pub actions: Vec<Tensor>,
    pub masks: Vec<Vec<f32>>,
    pub reset_lanes: Vec<Vec<u32>>,
}

pub(super) struct PrevN3Cache {
    pub(super) buf: Tensor,
    pub(super) lane_to_row: Vec<Option<u32>>,
}

impl PrevN3Cache {
    pub(super) fn gather_for_lanes(&self, selected_lanes: &[u32], device: Device) -> Result<Option<Tensor>> {
        let k = selected_lanes.len();
        if k == 0 {
            return Ok(None);
        }
        let mut rows = Vec::with_capacity(k);
        for &lane in selected_lanes {
            let Some(row) = self.lane_to_row.get(lane as usize).copied().flatten() else {
                return Ok(None);
            };
            rows.push(row);
        }
        if k == self.buf.dims()[0] && rows.iter().enumerate().all(|(i, &r)| r as usize == i) {
            return Ok(Some(self.buf.clone()));
        }
        let idx_dev = move_to(Tensor::from_slice(&rows, [k])?, device)?;
        Ok(Some(self.buf.index_select(0, &idx_dev)?))
    }

    pub(super) fn from_selected(
        n3: Tensor,
        selected_lanes: &[u32],
        invalidated_lanes: &[u32],
        batch: usize,
    ) -> Self {
        let mut lane_to_row = vec![None; batch];
        for (pos, &lane) in selected_lanes.iter().enumerate() {
            lane_to_row[lane as usize] = Some(pos as u32);
        }
        for &lane in invalidated_lanes {
            if let Some(slot) = lane_to_row.get_mut(lane as usize) {
                *slot = None;
            }
        }
        Self { buf: n3, lane_to_row }
    }
}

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
        target_prob
    } else {
        ((post_warmup as f64 / ramp_steps as f64) * target_prob as f64) as f32
    }
}

pub(super) type BatchFrameBoxes = Vec<Vec<FrameBox>>;

pub(super) fn extract_step_boxes(
    batch: &SequenceBatch,
    b: usize,
    l: usize,
    offset: usize,
    use_boxes: bool,
) -> Result<(Option<BatchFrameBoxes>, Option<BatchFrameBoxes>)> {
    let Some(fb) = use_boxes.then_some(batch.frame_boxes.as_ref()).flatten() else {
        return Ok((None, None));
    };
    ensure_omni!(fb.len() == b, "SequenceBatch frame_boxes batch len {} != batch size {b}", fb.len());
    let (cur_slot, next_slot) = (offset + l - 1, offset + l);
    let (mut cur, mut next) = (Vec::with_capacity(b), Vec::with_capacity(b));
    for (bi, ep_slots) in fb.iter().enumerate() {
        ensure_omni!(
            next_slot < ep_slots.len(),
            "SequenceBatch frame_boxes[{bi}] has {} slots, need > {next_slot}",
            ep_slots.len()
        );
        cur.push(ep_slots[cur_slot].clone());
        next.push(ep_slots[next_slot].clone());
    }
    Ok((Some(cur), Some(next)))
}

#[allow(clippy::too_many_arguments)]
fn pack_context_at_offset(
    batch: &SequenceBatch,
    use_u8: bool,
    ep_starts: &[usize],
    t: usize,
    offset: usize,
    frame_elems: usize,
    ctx_elems: usize,
    shape: [usize; 4],
    device: Device,
) -> Result<Tensor> {
    let b = ep_starts.len();
    if use_u8 {
        let mut buf = Vec::with_capacity(b * ctx_elems);
        for (bi, &ep_start) in ep_starts.iter().enumerate() {
            let base = (bi * t + offset) * frame_elems;
            push_context_frames(&batch.frames_u8, base, ep_start, frame_elems, ctx_elems, &mut buf);
        }
        u8_pixels_to_neg_one_tensor(buf, shape, device)
    } else {
        let mut buf = Vec::with_capacity(b * ctx_elems);
        for (bi, &ep_start) in ep_starts.iter().enumerate() {
            let base = (bi * t + offset) * frame_elems;
            push_context_frames(&batch.frames, base, ep_start, frame_elems, ctx_elems, &mut buf);
        }
        move_to(Tensor::from_vec(buf, shape)?, device)
    }
}

/// Pack a chronological context and its next-frame target, isolating episode boundaries.
/// GPU byte input has a separate single-upload path.
fn pack_frame_pair<T>(
    frames: &[T],
    [b, t, c, h, w]: [usize; 5],
    len: usize,
    offset: usize,
    starts: &[usize],
    device: Device,
    append: impl Fn(&mut Vec<f32>, &[T]),
) -> Result<(Tensor, Tensor)> {
    let frame_elems = c * h * w;
    let ctx_elems = len * frame_elems;
    let mut ctx = Vec::with_capacity(b * ctx_elems);
    let mut x1 = Vec::with_capacity(b * frame_elems);
    for (bi, &start) in starts.iter().enumerate() {
        let base = (bi * t + offset) * frame_elems;
        push_context_with(frames, base, start, frame_elems, ctx_elems, |src| append(&mut ctx, src));
        let next = base + ctx_elems;
        append(&mut x1, &frames[next..next + frame_elems]);
    }
    Ok((
        move_to(Tensor::from_vec(ctx, [b, c * len, h, w])?, device)?,
        move_to(Tensor::from_vec(x1, [b, c, h, w])?, device)?,
    ))
}

fn pack_reward_done(
    batch: &SequenceBatch,
    cfg: &OmniModelConfig,
    act_step: usize,
    has_rewards: bool,
    has_dones: bool,
    device: Device,
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let b = batch.shape[0];
    let steps = batch.shape[1] - 1;
    let rew = (cfg.predict_reward_done && has_rewards)
        .then(|| {
            let r: Vec<f32> = (0..b).map(|bi| batch.rewards[bi * steps + act_step]).collect();
            move_to(Tensor::from_vec(r, [b])?, device)
        })
        .transpose()?;
    let done = (cfg.predict_reward_done && has_dones)
        .then(|| {
            let d: Vec<u8> = (0..b).map(|bi| u8::from(batch.dones[bi * steps + act_step] == 1)).collect();
            move_to(Tensor::from_vec(d, [b])?, device)
        })
        .transpose()?;

    Ok((rew, done))
}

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
    let (l, c_z) = (cfg.context_len, cfg.latent_channels);
    ensure_omni!(
        c == c_z && t > prefix_offset + l,
        "SequenceBatch shape {:?} incompatible with latent_channels={c_z}, context_len={l}, prefix_offset={prefix_offset}",
        batch.shape
    );
    let use_u8 = batch.frames.is_empty() && !batch.frames_u8.is_empty();
    ensure_omni!(
        !batch.frames.is_empty() || !batch.frames_u8.is_empty(),
        "OmniTrainer requires non-empty float or u8 sequence frames"
    );
    ensure_omni!(
        !use_u8 || (!cfg.latent_space && c_z == 3),
        "OmniTrainer u8_frames requires pixel-space 3-channel RGB batches (got latent_space={}, latent_channels={c_z})",
        cfg.latent_space
    );

    let (offset, steps) = (prefix_offset, t - 1);
    let frame_elems = c_z
        .checked_mul(h)
        .and_then(|v| v.checked_mul(w))
        .ok_or_else(|| OmniError::Invalid("SequenceBatch frame size overflow".into()))?;
    let ctx_elems = l
        .checked_mul(frame_elems)
        .ok_or_else(|| OmniError::Invalid("SequenceBatch context size overflow".into()))?;
    let expected_total = b
        .checked_mul(t)
        .and_then(|v| v.checked_mul(frame_elems))
        .ok_or_else(|| OmniError::Invalid("SequenceBatch total frame count overflow".into()))?;
    let actual_total = if use_u8 { batch.frames_u8.len() } else { batch.frames.len() };
    ensure_omni!(
        actual_total == expected_total,
        "SequenceBatch has {actual_total} {}, expected {expected_total} for shape {:?}",
        if use_u8 { "u8 pixels" } else { "floats" },
        batch.shape
    );
    let act_step = offset + l - 1;
    let sf_steps = if want_sf { offset.min(l) } else { 0 };
    let isolate_boundaries = sf_steps > 1;
    let ep_starts_at = |off: usize| {
        if isolate_boundaries { interior_ep_start_slots(batch, b, l, steps, off) } else { vec![0usize; b] }
    };
    let target_ep_starts = ep_starts_at(offset);

    let (ctx, x1) = if use_u8 && !device.is_cpu() {
        let (n_ctx, n_x1) = (b * ctx_elems, b * frame_elems);
        let mut packed_u8 = Vec::with_capacity(n_ctx + n_x1);
        for (bi, &ep_start) in target_ep_starts.iter().enumerate() {
            let base = (bi * t + offset) * frame_elems;
            push_context_frames(&batch.frames_u8, base, ep_start, frame_elems, ctx_elems, &mut packed_u8);
        }
        for bi in 0..b {
            let x1_off = (bi * t + offset + l) * frame_elems;
            packed_u8.extend_from_slice(&batch.frames_u8[x1_off..x1_off + frame_elems]);
        }
        let _ng = no_grad();
        with_autocast(false, || -> Result<(Tensor, Tensor)> {
            let u8_dev = Tensor::from_vec(packed_u8, [n_ctx + n_x1])?.to_device(device)?;
            let f32_dev = u8_dev.u8_to_float_scale(2.0 / 255.0, DType::F32)?.sub_scalar(1.0)?;
            Ok((
                f32_dev.narrow(0, 0, n_ctx)?.reshape([b, c_z * l, h, w])?,
                f32_dev.narrow(0, n_ctx, n_x1)?.reshape([b, c_z, h, w])?,
            ))
        })?
    } else if use_u8 {
        pack_frame_pair(&batch.frames_u8, batch.shape, l, offset, &target_ep_starts, device, |dst, src| {
            dst.extend(src.iter().map(|&v| U8_TO_NEG_ONE_LUT[v as usize]));
        })?
    } else {
        pack_frame_pair(
            &batch.frames,
            batch.shape,
            l,
            offset,
            &target_ep_starts,
            device,
            Vec::extend_from_slice,
        )?
    };

    let (cur_boxes, next_boxes) = extract_step_boxes(batch, b, l, offset, use_boxes)?;
    let act = move_to(
        pack_action_window(batch, &cfg.action, b, l, steps, offset, &target_ep_starts, true)?,
        device,
    )?;
    let (rew, done) = pack_reward_done(batch, cfg, act_step, has_rewards, has_dones, device)?;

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
            let init_ctx = pack_context_at_offset(
                batch,
                use_u8,
                &ep_starts_at(start_off),
                t,
                start_off,
                frame_elems,
                ctx_elems,
                [b, c_z * l, h, w],
                device,
            )?;
            let actions = (0..sf_steps)
                .map(|k| {
                    let ep_s = ep_starts_at(start_off + k);
                    move_to(
                        pack_action_window(batch, &cfg.action, b, l, steps, start_off + k, &ep_s, false)?,
                        device,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            Some(SelfForcingChain { init_ctx, actions, masks, reset_lanes })
        } else {
            None
        }
    } else {
        None
    };

    Ok((
        UnpackedOmniStep {
            x1,
            ctx,
            act,
            rew,
            done,
            current: SlotLabels::ground_truth(cur_boxes),
            next: SlotLabels::ground_truth(next_boxes),
        },
        sf_chain,
    ))
}

pub(super) fn apply_self_forcing(
    model: &FoloOmniModel,
    gt_ctx: &Tensor,
    chain: &SelfForcingChain,
    sf_action_drop_prob: f32,
    ode_steps: usize,
    amp: bool,
    rng: &mut Rng,
) -> Result<Tensor> {
    let (b, cc, h, w) = gt_ctx.dims4()?;
    let cfg = model.config();
    let (l, c_z, k_steps) = (cfg.context_len, cfg.latent_channels, chain.actions.len());
    debug_assert_eq!(cc, c_z * l);
    let device = gt_ctx.device();
    let _ng = no_grad();
    let mut cur_ctx = chain.init_ctx.clone();

    if k_steps == 1 {
        let z0 = Tensor::randn_on([b, c_z, h, w], 0.0, 1.0, DType::F32, device, rng)?;
        let step_act = apply_current_action_dropout(
            &chain.actions[0],
            &cfg.action,
            b,
            l,
            sf_action_drop_prob,
            device,
            rng,
        )?;
        let x_self = integrate_self_forcing_euler(
            model,
            &z0,
            &cur_ctx,
            &step_act,
            None,
            None,
            ode_steps,
            cfg.latent_space,
            amp,
        )?;
        let gt_frame = gt_ctx.narrow(1, c_z * (l - 1), c_z)?;
        let mask_4d = move_to(Tensor::from_slice(&chain.masks[0], [b, 1, 1, 1])?, device)?;
        let next_frame = x_self.mul(&mask_4d)?.add(&gt_frame.mul(&mask_4d.rsub_scalar(1.0)?)?)?;
        return if l == 1 {
            Ok(next_frame)
        } else {
            Ok(Tensor::cat(&[cur_ctx.narrow(1, c_z, c_z * (l - 1))?, next_frame], 1)?)
        };
    }

    let mut prev_n3_cache: Option<PrevN3Cache> = None;
    let mut cur_act_window: Option<Tensor> = None;
    let use_prior = model.object_prior.is_some();

    for step in 0..k_steps {
        let gt_frame = gt_ctx.narrow(1, c_z * (l - k_steps + step), c_z)?;
        let gt_f32 = if gt_frame.dtype() == DType::F32 { gt_frame } else { gt_frame.to_dtype(DType::F32)? };
        let selected_lanes: Vec<u32> = chain.masks[step]
            .iter()
            .enumerate()
            .filter_map(|(bi, &m)| (m > 0.0).then_some(bi as u32))
            .collect();
        let rst = &chain.reset_lanes[step];
        let step_act_full = cur_act_window.as_ref().unwrap_or(&chain.actions[step]);

        let (next_frame, next_n3_cache, used_act_full) = if selected_lanes.is_empty() {
            (gt_f32, None, step_act_full.clone())
        } else {
            let k_sel = selected_lanes.len();
            let all_selected = k_sel == b;
            let (in_ctx, in_act) = if all_selected {
                (cur_ctx.clone(), step_act_full.clone())
            } else {
                let sel_idx = move_to(Tensor::from_slice(&selected_lanes, [k_sel])?, device)?;
                (cur_ctx.index_select(0, &sel_idx)?, step_act_full.index_select(0, &sel_idx)?)
            };
            let z0 = Tensor::randn_on([k_sel, c_z, h, w], 0.0, 1.0, DType::F32, device, rng)?;
            let in_act = apply_current_action_dropout(
                &in_act,
                &cfg.action,
                k_sel,
                l,
                sf_action_drop_prob,
                device,
                rng,
            )?;
            let cached_prev_n3 = if use_prior && l >= 2 {
                prev_n3_cache
                    .as_ref()
                    .map(|c| c.gather_for_lanes(&selected_lanes, device))
                    .transpose()?
                    .flatten()
            } else {
                None
            };
            let pctx = with_autocast(amp, || {
                use_prior
                    .then(|| model.extract_perception_context_with_prev_n3(&in_ctx, cached_prev_n3.as_ref()))
                    .transpose()
            })?;
            let x_self = integrate_self_forcing_euler(
                model,
                &z0,
                &in_ctx,
                &in_act,
                None,
                pctx.as_ref(),
                ode_steps,
                cfg.latent_space,
                amp,
            )?;
            let next_cache = (step + 1 < k_steps && l >= 2)
                .then(|| pctx.map(|c| PrevN3Cache::from_selected(c.n3, &selected_lanes, rst, b)))
                .flatten();
            let frame = if all_selected {
                x_self
            } else {
                merge_rows_at_lanes(gt_f32, x_self, &selected_lanes, b, device)?
            };
            let used_full = if step + 1 < k_steps && sf_action_drop_prob > 0.0 && l >= 2 {
                if all_selected {
                    in_act
                } else {
                    let base = align_action_flag_width(step_act_full, &in_act, &cfg.action, device)?;
                    merge_rows_at_lanes(base, in_act, &selected_lanes, b, device)?
                }
            } else {
                step_act_full.clone()
            };
            (frame, next_cache, used_full)
        };

        if step + 1 < k_steps && sf_action_drop_prob > 0.0 && l >= 2 {
            cur_act_window = Some(advance_carried_action_window(
                &used_act_full,
                &chain.actions[step + 1],
                rst,
                &cfg.action,
                b,
                l,
                device,
            )?);
        }

        prev_n3_cache = next_n3_cache;
        let shifted = Tensor::cat(&[cur_ctx.narrow(1, c_z, c_z * (l - 1))?, next_frame.clone()], 1)?;
        cur_ctx = if rst.is_empty() {
            shifted
        } else if rst.len() == b {
            Tensor::cat(&vec![next_frame; l], 1)?
        } else {
            let rst_idx = move_to(Tensor::from_slice(rst, [rst.len()])?, device)?;
            let rst_rows = Tensor::cat(&vec![next_frame.index_select(0, &rst_idx)?; l], 1)?;
            merge_rows_at_lanes(shifted, rst_rows, rst, b, device)?
        };
    }

    Ok(cur_ctx)
}

pub(super) fn align_action_flag_width(
    tensor: &Tensor,
    reference: &Tensor,
    action_cfg: &WorldActionConfig,
    device: Device,
) -> Result<Tensor> {
    if let WorldActionConfig::Continuous { dim } = *action_cfg
        && let (&[b, l, d], &[_, _, ref_d]) = (tensor.dims(), reference.dims())
        && d == dim
        && ref_d == dim + 1
    {
        let ones = Tensor::full_with([b, l, 1], 1.0, tensor.dtype(), device)?;
        return Ok(Tensor::cat(&[tensor.clone(), ones], 2)?);
    }
    Ok(tensor.clone())
}

/// Shift the carried action window forward by one step per lane, carrying the actual (possibly
/// dropped) actions supplied to the previous generated step into slots `0..L-1`, preserving
/// `next_gt`'s recorded current action in slot `L-1`, and resetting `reset_lanes` to `next_gt`.
pub(super) fn advance_carried_action_window(
    prev_used: &Tensor,
    next_gt: &Tensor,
    reset_lanes: &[u32],
    action_cfg: &WorldActionConfig,
    b: usize,
    l: usize,
    device: Device,
) -> Result<Tensor> {
    if l <= 1 {
        return Ok(next_gt.clone());
    }
    let prev_dev =
        if prev_used.device() == device { prev_used.clone() } else { prev_used.to_device(device)? };
    let next_dev = if next_gt.device() == device { next_gt.clone() } else { next_gt.to_device(device)? };
    let prev_aligned = align_action_flag_width(&prev_dev, &next_dev, action_cfg, device)?;
    let next_aligned = align_action_flag_width(&next_dev, &prev_aligned, action_cfg, device)?;
    let past = prev_aligned.narrow(1, 1, l - 1)?;
    let cur = next_aligned.narrow(1, l - 1, 1)?;
    let shifted = Tensor::cat(&[past, cur], 1)?;
    if reset_lanes.is_empty() {
        Ok(shifted)
    } else if reset_lanes.len() == b {
        Ok(next_aligned)
    } else {
        let rst_idx = move_to(Tensor::from_slice(reset_lanes, [reset_lanes.len()])?, device)?;
        let rst_rows = next_aligned.index_select(0, &rst_idx)?;
        merge_rows_at_lanes(shifted, rst_rows, reset_lanes, b, device)
    }
}

pub(super) fn interior_ep_start_slots(
    batch: &SequenceBatch,
    b: usize,
    l: usize,
    steps: usize,
    offset: usize,
) -> Vec<usize> {
    let mut ep_starts = vec![0usize; b];
    if l > 1 && batch.dones.len() >= b * steps {
        for (bi, start_slot) in ep_starts.iter_mut().enumerate() {
            *start_slot = (0..(l - 1))
                .rev()
                .find(|&slot| batch.dones[bi * steps + offset + slot] != 0)
                .map_or(0, |slot| slot + 1);
        }
    }
    ep_starts
}

fn push_context_with<T>(
    frames: &[T],
    base: usize,
    ep_start: usize,
    frame_elems: usize,
    ctx_elems: usize,
    mut push: impl FnMut(&[T]),
) {
    if ep_start == 0 {
        push(&frames[base..base + ctx_elems]);
    } else {
        let first_off = base + ep_start * frame_elems;
        let first_frame = &frames[first_off..first_off + frame_elems];
        for _ in 0..ep_start {
            push(first_frame);
        }
        push(&frames[first_off..base + ctx_elems]);
    }
}

fn push_context_frames<T: Copy>(
    frames: &[T],
    base: usize,
    ep_start: usize,
    frame_elems: usize,
    ctx_elems: usize,
    dst: &mut Vec<T>,
) {
    push_context_with(frames, base, ep_start, frame_elems, ctx_elems, |s| dst.extend_from_slice(s));
}

#[allow(clippy::too_many_arguments)]
pub(super) fn pack_action_window(
    batch: &SequenceBatch,
    action_cfg: &WorldActionConfig,
    b: usize,
    l: usize,
    steps: usize,
    offset: usize,
    ep_start_slots: &[usize],
    force_last_valid: bool,
) -> Result<Tensor> {
    let is_valid = |slot: usize, ep_start: usize, idx: usize| {
        slot >= ep_start
            && ((force_last_valid && slot + 1 == l) || batch.step_mask.get(idx).copied().unwrap_or(1) != 0)
    };
    match *action_cfg {
        WorldActionConfig::Discrete { num_actions } => {
            let null_idx = num_actions as u32;
            let mut a = Vec::with_capacity(b * l);
            for (bi, &ep_start) in ep_start_slots.iter().enumerate() {
                for slot in 0..l {
                    let idx = bi * steps + offset + slot;
                    a.push(if is_valid(slot, ep_start, idx) {
                        batch.actions_discrete[idx]
                    } else {
                        null_idx
                    });
                }
            }
            Ok(Tensor::from_vec(a, [b, l])?)
        }
        WorldActionConfig::Continuous { dim } => {
            let mut a = Vec::with_capacity(b * l * (dim + 1));
            for (bi, &ep_start) in ep_start_slots.iter().enumerate() {
                for slot in 0..l {
                    let idx = bi * steps + offset + slot;
                    if is_valid(slot, ep_start, idx) {
                        a.extend_from_slice(&batch.actions_continuous[idx * dim..(idx + 1) * dim]);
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
