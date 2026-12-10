//! Sequence-batch unpacking (with per-frame `FrameBox` extraction), single-step & multi-step
//! autoregressive Self-Forcing context substitution (with `prev_n3` caching and reward-head
//! skipping), and truncated BPTT unrolling through `SpatialMemoryCell` for [`super::OmniTrainer`].

mod bptt;

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::{FrameBox, SequenceBatch};
use folo_world::WorldActionConfig;

use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};
use crate::model::{FoloOmniModel, OmniVelocityOpts};

pub(super) use bptt::{OmniBpttOptions, compute_omni_bptt_microbatch};

/// Exact lookup table mapping `u8` RGB pixels `0..=255` to `[-1.0, 1.0]` (`v * (2.0 / 255.0) - 1.0`),
/// matching `folo_data::world::FrameNormalize::NegOneToOne` bit-for-bit.
pub(super) const U8_TO_NEG_ONE_LUT: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        t[i] = i as f32 * (2.0 / 255.0) - 1.0;
        i += 1;
    }
    t[255] = 1.0;
    t
};

/// Convert packed planar `u8` pixels (`0..=255`) into a `[-1.0, 1.0]` `F32` tensor on `device`,
/// uploading raw `u8` bytes over PCIe and converting on GPU via `u8_to_float_scale` when on GPU.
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

/// Cached per-lane `n3(c_prev)` buffer (`[N_cached, nc3, H/8, W/8]`) paired with a batch-indexed
/// lookup table `lane_to_row[bi] = Some(row)` for lanes whose `c_prev` matches `buf[row]`.
pub(super) struct PrevN3Cache {
    pub(super) buf: Tensor,
    pub(super) lane_to_row: Vec<Option<u32>>,
}

impl PrevN3Cache {
    /// Gather cached `prev_n3` for every lane in `selected_lanes`, returning `Ok(None)` if any
    /// selected lane lacks a valid cached entry.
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
        let buf_rows = self.buf.dims()[0];
        if k == buf_rows && rows.iter().enumerate().all(|(i, &r)| r as usize == i) {
            return Ok(Some(self.buf.clone()));
        }
        let idx_cpu = Tensor::from_slice(&rows, [k])?;
        let idx_dev = if device.is_cpu() { idx_cpu } else { idx_cpu.to_device(device)? };
        Ok(Some(self.buf.index_select(0, &idx_dev)?))
    }

    /// Build the next step's cache from `n3` computed on `selected_lanes`, invalidating any
    /// `invalidated_lanes` (e.g. episode-boundary resets).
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

pub(super) type BatchFrameBoxes = Vec<Vec<FrameBox>>;

/// Extract per-sample `(cur_boxes, next_boxes)` at frame slots `(offset + L - 1, offset + L)` when
/// `use_boxes` is true and `batch.frame_boxes` is present.
pub(super) fn extract_step_boxes(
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
    let use_u8 = batch.frames.is_empty() && !batch.frames_u8.is_empty();
    if batch.frames.is_empty() && batch.frames_u8.is_empty() {
        return Err(OmniError::Invalid("OmniTrainer requires non-empty float or u8 sequence frames".into()));
    }
    if use_u8 && (cfg.latent_space || c_z != 3) {
        return Err(OmniError::Invalid(format!(
            "OmniTrainer u8_frames requires pixel-space 3-channel RGB batches (got latent_space={}, latent_channels={c_z})",
            cfg.latent_space
        )));
    }

    let offset = prefix_offset;
    let steps = t - 1;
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
    if actual_total != expected_total {
        return Err(OmniError::Invalid(format!(
            "SequenceBatch has {actual_total} {}, expected {expected_total} for shape {:?}",
            if use_u8 { "u8 pixels" } else { "floats" },
            batch.shape
        )));
    }
    let act_step = offset + l - 1;

    let sf_steps = if want_sf { offset.min(l) } else { 0 };
    let isolate_boundaries = sf_steps > 1;
    let target_ep_starts = if isolate_boundaries {
        interior_ep_start_slots(batch, b, l, steps, offset)
    } else {
        vec![0usize; b]
    };

    let (ctx, x1) = if use_u8 {
        if device.is_cpu() {
            let mut ctx_buf = Vec::with_capacity(b * ctx_elems);
            let mut x1_buf = Vec::with_capacity(b * frame_elems);
            for (bi, &ep_start) in target_ep_starts.iter().enumerate() {
                let base = bi * t * frame_elems + offset * frame_elems;
                push_context_frames_u8_to_f32(
                    &batch.frames_u8,
                    base,
                    ep_start,
                    frame_elems,
                    ctx_elems,
                    &mut ctx_buf,
                );
                let x1_off = base + ctx_elems;
                x1_buf.extend(
                    batch.frames_u8[x1_off..x1_off + frame_elems]
                        .iter()
                        .map(|&v| U8_TO_NEG_ONE_LUT[v as usize]),
                );
            }
            (Tensor::from_vec(ctx_buf, [b, c_z * l, h, w])?, Tensor::from_vec(x1_buf, [b, c_z, h, w])?)
        } else {
            let n_ctx = b * ctx_elems;
            let n_x1 = b * frame_elems;
            let mut packed_u8 = Vec::with_capacity(n_ctx + n_x1);
            for (bi, &ep_start) in target_ep_starts.iter().enumerate() {
                let base = bi * t * frame_elems + offset * frame_elems;
                push_context_frames(&batch.frames_u8, base, ep_start, frame_elems, ctx_elems, &mut packed_u8);
            }
            for bi in 0..b {
                let x1_off = bi * t * frame_elems + (offset + l) * frame_elems;
                packed_u8.extend_from_slice(&batch.frames_u8[x1_off..x1_off + frame_elems]);
            }
            let _ng = no_grad();
            with_autocast(false, || -> Result<(Tensor, Tensor)> {
                let u8_dev = Tensor::from_vec(packed_u8, [n_ctx + n_x1])?.to_device(device)?;
                let f32_dev = u8_dev.u8_to_float_scale(2.0 / 255.0, DType::F32)?.sub_scalar(1.0)?;
                let ctx = f32_dev.narrow(0, 0, n_ctx)?.reshape([b, c_z * l, h, w])?;
                let x1 = f32_dev.narrow(0, n_ctx, n_x1)?.reshape([b, c_z, h, w])?;
                Ok((ctx, x1))
            })?
        }
    } else {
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
        if !device.is_cpu() {
            ctx = ctx.to_device(device)?;
            x1 = x1.to_device(device)?;
        }
        (ctx, x1)
    };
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
            let init_ctx = if use_u8 {
                let mut init_buf = Vec::with_capacity(b * ctx_elems);
                for (bi, &ep_start) in init_ep_starts.iter().enumerate() {
                    let base = bi * t * frame_elems + start_off * frame_elems;
                    push_context_frames(
                        &batch.frames_u8,
                        base,
                        ep_start,
                        frame_elems,
                        ctx_elems,
                        &mut init_buf,
                    );
                }
                u8_pixels_to_neg_one_tensor(init_buf, [b, c_z * l, h, w], device)?
            } else {
                let mut init_buf = Vec::with_capacity(b * ctx_elems);
                for (bi, &ep_start) in init_ep_starts.iter().enumerate() {
                    let base = bi * t * frame_elems + start_off * frame_elems;
                    push_context_frames(&batch.frames, base, ep_start, frame_elems, ctx_elems, &mut init_buf);
                }
                let mut init_ctx = Tensor::from_vec(init_buf, [b, c_z * l, h, w])?;
                if !device.is_cpu() {
                    init_ctx = init_ctx.to_device(device)?;
                }
                init_ctx
            };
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
        act = act.to_device(device)?;
        rew = rew.map(|t| t.to_device(device)).transpose()?;
        done = done.map(|t| t.to_device(device)).transpose()?;
    }

    Ok((UnpackedOmniStep { x1, ctx, act, rew, done, cur_boxes, next_boxes }, sf_chain))
}

/// Roll out `chain` (`1..=L` detached `no_grad` 1-step `t = 0` predictions) and substitute the
/// final `K` context slots of `gt_ctx` for eligible samples.
///
/// Skips [`crate::OmniRewardDoneHead`] on every rollout step and carries cached `prev_n3` across
/// consecutive Self-Forcing steps (`k_steps >= 2`), halving perception compute per step.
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
    let no_aux = OmniVelocityOpts { emit_future: false, compute_reward_done: false };

    let _ng = no_grad();
    let mut cur_ctx = chain.init_ctx.clone();

    if k_steps == 1 {
        let t_zero = Tensor::zeros_with([b], DType::F32, device)?;
        let tau_zero = Tensor::zeros_with([b], DType::F32, device)?;
        let z0 = Tensor::randn_on([b, c_z, h, w], 0.0, 1.0, DType::F32, device, rng)?;
        let pred = {
            let _amp = amp.then(folo_core::autocast);
            model.predict_velocity_omni_opts(
                &z0,
                &cur_ctx,
                &t_zero,
                &tau_zero,
                &chain.actions[0],
                None,
                None,
                no_aux,
            )?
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

    let mut prev_n3_cache: Option<PrevN3Cache> = None;
    let use_prior = model.object_prior.is_some();

    for step in 0..k_steps {
        let gt_slot = l - k_steps + step;
        let gt_frame = gt_ctx.narrow(1, c_z * gt_slot, c_z)?;
        let gt_f32 = if gt_frame.dtype() == DType::F32 { gt_frame } else { gt_frame.to_dtype(DType::F32)? };
        let selected_lanes: Vec<u32> = chain.masks[step]
            .iter()
            .enumerate()
            .filter_map(|(bi, &m)| (m > 0.0).then_some(bi as u32))
            .collect();
        let rst = &chain.reset_lanes[step];

        let (next_frame, next_n3_cache) = if selected_lanes.is_empty() {
            (gt_f32, None)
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

            let cached_prev_n3 = if use_prior && l >= 2 {
                prev_n3_cache
                    .as_ref()
                    .map(|c| c.gather_for_lanes(&selected_lanes, device))
                    .transpose()?
                    .flatten()
            } else {
                None
            };

            let (pred, next_cache) = {
                let _amp = amp.then(folo_core::autocast);
                let pctx = if use_prior {
                    Some(model.extract_perception_context_with_prev_n3(&in_ctx, cached_prev_n3.as_ref())?)
                } else {
                    None
                };
                let pred = model.predict_velocity_omni_opts(
                    &z0,
                    &in_ctx,
                    &t_zero,
                    &tau_zero,
                    &in_act,
                    None,
                    pctx.as_ref(),
                    no_aux,
                )?;
                let next_cache = if step + 1 < k_steps && l >= 2 {
                    pctx.map(|c| PrevN3Cache::from_selected(c.n3, &selected_lanes, rst, b))
                } else {
                    None
                };
                (pred, next_cache)
            };

            let v_f32 = if pred.velocity.dtype() == DType::F32 {
                pred.velocity
            } else {
                pred.velocity.to_dtype(DType::F32)?
            };
            let x_self = if cfg.latent_space { z0.add(&v_f32)? } else { z0.add(&v_f32)?.clamp(-1.0, 1.0)? };

            let frame = if all_selected {
                x_self
            } else {
                let mut merge: Vec<u32> = (0..b as u32).collect();
                for (pos, &lane) in selected_lanes.iter().enumerate() {
                    merge[lane as usize] = (b + pos) as u32;
                }
                let merge_cpu = Tensor::from_slice(&merge, [b])?;
                let merge_idx = if device.is_cpu() { merge_cpu } else { merge_cpu.to_device(device)? };
                Tensor::cat(&[gt_f32, x_self], 0)?.index_select(0, &merge_idx)?
            };
            (frame, next_cache)
        };

        prev_n3_cache = next_n3_cache;
        let tail = cur_ctx.narrow(1, c_z, c_z * (l - 1))?;
        let shifted = Tensor::cat(&[tail, next_frame.clone()], 1)?;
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

pub(super) fn push_context_frames<T: Copy>(
    frames: &[T],
    base: usize,
    ep_start: usize,
    frame_elems: usize,
    ctx_elems: usize,
    dst: &mut Vec<T>,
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

fn push_context_frames_u8_to_f32(
    frames_u8: &[u8],
    base: usize,
    ep_start: usize,
    frame_elems: usize,
    ctx_elems: usize,
    dst: &mut Vec<f32>,
) {
    if ep_start == 0 {
        dst.extend(frames_u8[base..base + ctx_elems].iter().map(|&v| U8_TO_NEG_ONE_LUT[v as usize]));
    } else {
        let first_off = base + ep_start * frame_elems;
        let first_frame = &frames_u8[first_off..first_off + frame_elems];
        for _ in 0..ep_start {
            dst.extend(first_frame.iter().map(|&v| U8_TO_NEG_ONE_LUT[v as usize]));
        }
        dst.extend(frames_u8[first_off..base + ctx_elems].iter().map(|&v| U8_TO_NEG_ONE_LUT[v as usize]));
    }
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
