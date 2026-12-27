//! Sequence-batch unpacking and multi-step autoregressive Self-Forcing context substitution for
//! [`super::WorldTrainer`].

use folo_core::Result as CoreResult;
use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::SequenceBatch;

use crate::codec::to_device_if_needed;
use crate::config::{WorldActionConfig, WorldModelConfig};
use crate::error::Result;
use crate::model::{WorldModel, match_dtype};

/// Build a 1D `U32` batch-row index tensor on `device`.
pub(super) fn lane_indices_tensor(lanes: &[u32], device: Device) -> Result<Tensor> {
    to_device_if_needed(Tensor::from_slice(lanes, [lanes.len()])?, device)
}

/// Gather batch rows `lanes` from `tensor` on `device`.
pub(super) fn select_rows(tensor: &Tensor, lanes: &[u32], device: Device) -> Result<Tensor> {
    let idx = lane_indices_tensor(lanes, device)?;
    Ok(tensor.index_select(0, &idx)?)
}

/// Detached 1-step `t = 0` Euler self-forcing prediction `x1_hat = z0 + v_theta(z0, ctx, 0, 0, act[, h])`,
/// clamped to `[-1, 1]` iff `!latent_space`.
#[allow(clippy::too_many_arguments)]
pub(super) fn predict_self_forcing_frame<W: WorldModel + ?Sized>(
    model: &W,
    in_ctx: &Tensor,
    in_act: &Tensor,
    in_h: Option<&Tensor>,
    k_sel: usize,
    c_z: usize,
    h: usize,
    w: usize,
    amp: Option<bool>,
    latent_space: bool,
    device: Device,
    rng: &mut Rng,
) -> Result<Tensor> {
    let t_zero = Tensor::zeros_with([k_sel], DType::F32, device)?;
    let tau_zero = Tensor::zeros_with([k_sel], DType::F32, device)?;
    let z0 = Tensor::randn_on([k_sel, c_z, h, w], 0.0, 1.0, DType::F32, device, rng)?;
    let pred = match amp {
        Some(on) => {
            let _amp = on.then(folo_core::autocast);
            model.predict_velocity_with_memory(&z0, in_ctx, &t_zero, &tau_zero, in_act, in_h)?
        }
        None => model.predict_velocity_with_memory(&z0, in_ctx, &t_zero, &tau_zero, in_act, in_h)?,
    };
    with_autocast(false, || -> Result<Tensor> {
        let v_f32 = match_dtype(&pred.velocity, DType::F32)?;
        Ok(if latent_space { z0.add(&v_f32)? } else { z0.add(&v_f32)?.clamp(-1.0, 1.0)? })
    })
}

/// Run detached 1-step `t = 0` self-forcing on compacted `selected_lanes` and merge the resulting
/// frames into `gt_frame` (`[B, C_z, H, W]`, `F32`).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_selected_self_forcing_step<W: WorldModel + ?Sized>(
    model: &W,
    gt_frame: Tensor,
    src_ctx: &Tensor,
    src_act: &Tensor,
    src_h: Option<&Tensor>,
    selected_lanes: &[u32],
    amp: Option<bool>,
    rng: &mut Rng,
) -> Result<Tensor> {
    let (b, c_z, h, w) = gt_frame.dims4()?;
    let k_sel = selected_lanes.len();
    let device = gt_frame.device();
    let all_selected = k_sel == b;
    let (in_ctx, in_act, in_h) = if all_selected {
        (src_ctx.clone(), src_act.clone(), src_h.cloned())
    } else {
        let idx = lane_indices_tensor(selected_lanes, device)?;
        (
            src_ctx.index_select(0, &idx)?,
            src_act.index_select(0, &idx)?,
            src_h.map(|hm| hm.index_select(0, &idx)).transpose()?,
        )
    };
    let x_self = predict_self_forcing_frame(
        model,
        &in_ctx,
        &in_act,
        in_h.as_ref(),
        k_sel,
        c_z,
        h,
        w,
        amp,
        model.config().latent_space,
        device,
        rng,
    )?;
    if all_selected { Ok(x_self) } else { merge_selected_lanes(gt_frame, x_self, selected_lanes, b, device) }
}

/// Merge `updates` (for batch rows `lanes`) into `base` (of batch size `b`) via a single
/// `cat + index_select` without `0 * Inf/NaN` arithmetic.
pub(super) fn merge_selected_lanes(
    base: Tensor,
    updates: Tensor,
    lanes: &[u32],
    b: usize,
    device: Device,
) -> Result<Tensor> {
    let mut merge: Vec<u32> = (0..b as u32).collect();
    for (pos, &lane) in lanes.iter().enumerate() {
        merge[lane as usize] = (b + pos) as u32;
    }
    select_rows(&Tensor::cat(&[base, updates], 0)?, &merge, device)
}

/// Unpacked `(x1, context, action, reward, done)` tensors for one training microbatch.
pub(super) type UnpackedBatch = (Tensor, Tensor, Tensor, Option<Tensor>, Option<Tensor>);

/// Preceding-step context/action inputs and per-sample eligibility masks for `K`-step Self-Forcing
/// (`1 <= K <= context_len`).
pub struct SelfForcingChain {
    /// Initial context `[B, C_z * L, H, W]` at the start of the `K`-step chain (`K = actions.len()`).
    pub init_ctx: Tensor,
    /// Action history tensor `[B, L]` / `[B, L, dim + 1]` for each autoregressive step `0..K`.
    pub actions: Vec<Tensor>,
    /// Per-sample eligibility weights `[B]` for each step `0..K` (`1.0` = valid non-boundary step).
    pub masks: Vec<Vec<f32>>,
    /// Per-step lane indices (`0..B`) where transition `start_off + k + L - 1` ended an episode
    /// (`dones != 0`), so the sliding context resets to `RepeatFirst(gt_frame)` for subsequent steps.
    pub reset_lanes: Vec<Vec<u32>>,
}

/// Unpack a single target transition `(x1, ctx, act, rew, done)` at `offset` from `batch`,
/// optionally isolating interior episode boundaries (`RepeatFirst` frames + null pre-reset actions).
#[allow(clippy::too_many_arguments)]
pub(super) fn unpack_target_step(
    batch: &SequenceBatch,
    offset: usize,
    cfg: &WorldModelConfig,
    has_rewards: bool,
    has_dones: bool,
    isolate_boundaries: bool,
    device: Device,
) -> Result<UnpackedBatch> {
    let [_, t, c, ..] = batch.shape;
    let l = cfg.context_len;
    let c_z = cfg.latent_channels;
    invalid_if!(
        c != c_z || t < offset + l + 1,
        "SequenceBatch shape {:?} incompatible with latent_channels={c_z}, context_len={l}, offset={offset}",
        batch.shape
    );
    invalid_if!(batch.frames.is_empty(), "WorldTrainer requires float frames (`u8_frames = false`)");

    let window = TrainingWindow::new(batch, &cfg.action, l, device);
    let starts = window.starts(offset, isolate_boundaries);
    let (ctx, x1) = window.frame_pair(&batch.frames, offset, &starts, Vec::extend_from_slice)?;
    let act = window.actions(offset, &starts, true)?;
    let (rew, done) = window.targets(
        offset,
        cfg.predict_reward_done && has_rewards,
        cfg.predict_reward_done && has_dones,
    )?;
    Ok((x1, ctx, act, rew, done))
}

/// Unpack the target transition `(x1, ctx, act, rew, done)` starting at `prefix_offset` from `batch`.
///
/// Supports both pixel-space batches (`C == 3`) and pre-encoded latent batches (`C == cfg.latent_channels`).
/// Direct callers (`prefix_offset = 0`) always supervise the first target frame (`frames[L]`),
/// preserving backwards compatibility for arbitrary `T >= L + 1` batches. When the trainer-owned
/// loader requests `prefix_offset` preceding context frames (`1..=L`, keeping `rollout_len = 1`
/// so episode-final terminal transitions remain included), `want_sf = true` also extracts the
/// preceding `K = prefix_offset.min(L)` Self-Forcing chain.
#[allow(clippy::too_many_arguments)]
pub(super) fn unpack_batch(
    batch: &SequenceBatch,
    cfg: &WorldModelConfig,
    prefix_offset: usize,
    has_rewards: bool,
    has_dones: bool,
    want_sf: bool,
    device: Device,
) -> Result<(UnpackedBatch, Option<SelfForcingChain>)> {
    let l = cfg.context_len;
    let sf_steps = if want_sf { prefix_offset.min(l) } else { 0 };
    // Isolate interior episode boundaries (`RepeatFirst` frames + null pre-reset actions) when
    // running an active multi-step Self-Forcing chain (`sf_steps > 1`), while preserving exact
    // pre-PR behavior during warmup (`!want_sf`), single-step Self-Forcing (`sf_steps == 1`),
    // teacher-forced batches, and direct `step_batch` calls for bit-exact legacy checkpoint resume.
    let isolate_boundaries = sf_steps > 1;
    let unpacked =
        unpack_target_step(batch, prefix_offset, cfg, has_rewards, has_dones, isolate_boundaries, device)?;

    let window = TrainingWindow::new(batch, &cfg.action, l, device);
    let sf_chain = window
        .self_forcing(prefix_offset, sf_steps, has_dones, |off, starts| window.float_context(off, starts))?;
    Ok((unpacked, sf_chain))
}

/// Roll out `chain` (`1..=L` detached `no_grad` 1-step `t = 0` predictions) and substitute the
/// final `K` context slots `[L - K .. L]` of `gt_ctx` for every eligible sample (`mask[bi] == 1.0`).
///
/// When `K == 1`, preserves exact bit-for-bit single-step RNG and tensor behavior. When `K > 1`,
/// compacts each chain step to its eligible non-boundary lanes (skipping steps with zero eligible
/// lanes) and feeds each step's predicted frame into the sliding context window so the model trains
/// directly on `K`-step compounding autoregressive drift.
///
/// Pixel-space predictions (`!model.config().latent_space`) are clamped to `[-1, 1]`; latent-space
/// Gaussian latents (`model.config().latent_space == true`) remain unclamped.
pub(super) fn apply_self_forcing<W: WorldModel + ?Sized>(
    model: &W,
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
    debug_assert!(k_steps >= 1 && k_steps <= l);
    let device = gt_ctx.device();

    let _ng = no_grad();
    let mut cur_ctx = chain.init_ctx.clone();

    if k_steps == 1 {
        let x_self = predict_self_forcing_frame(
            model,
            &cur_ctx,
            &chain.actions[0],
            None,
            b,
            c_z,
            h,
            w,
            Some(amp),
            cfg.latent_space,
            device,
            rng,
        )?;
        let gt_frame = gt_ctx.narrow(1, c_z * (l - 1), c_z)?;
        let mask_4d = to_device_if_needed(Tensor::from_slice(&chain.masks[0], [b, 1, 1, 1])?, device)?;
        let keep_gt = mask_4d.rsub_scalar(1.0)?;
        let next_frame = x_self.mul(&mask_4d)?.add(&gt_frame.mul(&keep_gt)?)?;

        return if l == 1 {
            Ok(next_frame)
        } else {
            let tail = cur_ctx.narrow(1, c_z, c_z * (l - 1))?;
            Ok(Tensor::cat(&[tail, next_frame], 1)?)
        };
    }

    debug_assert!(l > 1);

    for step in 0..k_steps {
        // Ground-truth frame corresponding to this step lives at slot `l - k_steps + step` of `gt_ctx`.
        let gt_slot = l - k_steps + step;
        let gt_f32 = match_dtype(&gt_ctx.narrow(1, c_z * gt_slot, c_z)?, DType::F32)?;
        let selected_lanes: Vec<u32> = chain.masks[step]
            .iter()
            .enumerate()
            .filter_map(|(bi, &m)| (m > 0.0).then_some(bi as u32))
            .collect();

        let next_frame = if selected_lanes.is_empty() {
            gt_f32
        } else {
            run_selected_self_forcing_step(
                model,
                gt_f32,
                &cur_ctx,
                &chain.actions[step],
                None,
                &selected_lanes,
                Some(amp),
                rng,
            )?
        };

        let tail = cur_ctx.narrow(1, c_z, c_z * (l - 1))?;
        let shifted = Tensor::cat(&[tail, next_frame.clone()], 1)?;
        let rst = &chain.reset_lanes[step];
        cur_ctx = if rst.is_empty() {
            shifted
        } else if rst.len() == b {
            Tensor::cat(&vec![next_frame; l], 1)?
        } else {
            let rst_rows = Tensor::cat(&vec![select_rows(&next_frame, rst, device)?; l], 1)?;
            merge_selected_lanes(shifted, rst_rows, rst, b, device)?
        };
    }

    Ok(cur_ctx)
}

/// Common tensor packing for a validated sequence batch, at any target offset.
pub struct TrainingWindow<'a> {
    batch: &'a SequenceBatch,
    action: &'a WorldActionConfig,
    len: usize,
    device: Device,
}

impl<'a> TrainingWindow<'a> {
    /// Borrow a batch after the trainer has checked its shape and frame storage.
    pub fn new(batch: &'a SequenceBatch, action: &'a WorldActionConfig, len: usize, device: Device) -> Self {
        Self { batch, action, len, device }
    }

    fn place(&self, t: Tensor) -> CoreResult<Tensor> {
        if self.device.is_cpu() { Ok(t) } else { t.to_device(self.device) }
    }

    /// First context slot after the most recent episode boundary in each lane.
    pub fn starts(&self, offset: usize, isolate: bool) -> Vec<usize> {
        let [b, t, ..] = self.batch.shape;
        let mut starts = vec![0; b];
        let steps = t - 1;
        if isolate && self.len > 1 && self.batch.dones.len() >= b * steps {
            for (bi, start) in starts.iter_mut().enumerate() {
                let base = bi * steps + offset;
                *start = (0..self.len - 1)
                    .rev()
                    .find(|&slot| self.batch.dones[base + slot] != 0)
                    .map_or(0, |slot| slot + 1);
            }
        }
        starts
    }

    /// Append padded context frames to a caller-owned upload buffer.
    pub fn append_contexts<T: Copy>(&self, frames: &[T], offset: usize, starts: &[usize], out: &mut Vec<T>) {
        let [_, t, c, h, w] = self.batch.shape;
        let frame = c * h * w;
        for (bi, &start) in starts.iter().enumerate() {
            let base = (bi * t + offset) * frame;
            push_context_with(frames, base, start, frame, self.len * frame, |src| out.extend_from_slice(src));
        }
    }

    /// Pack the initial context of a self-forcing chain from floating-point frames.
    pub fn float_context(&self, offset: usize, starts: &[usize]) -> CoreResult<Tensor> {
        let [b, _, c, h, w] = self.batch.shape;
        let mut data = Vec::with_capacity(b * self.len * c * h * w);
        self.append_contexts(&self.batch.frames, offset, starts, &mut data);
        self.place(Tensor::from_vec(data, [b, c * self.len, h, w])?)
    }

    /// Pack context and next-frame tensors with the trainer's frame conversion.
    pub fn frame_pair<T>(
        &self,
        frames: &[T],
        offset: usize,
        starts: &[usize],
        append: impl Fn(&mut Vec<f32>, &[T]),
    ) -> CoreResult<(Tensor, Tensor)> {
        let [b, t, c, h, w] = self.batch.shape;
        let len = self.len;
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
            self.place(Tensor::from_vec(ctx, [b, c * len, h, w])?)?,
            self.place(Tensor::from_vec(x1, [b, c, h, w])?)?,
        ))
    }

    /// Pack null actions before each boundary and in masked slots, except the supervised target.
    pub fn actions(
        &self,
        offset: usize,
        ep_start_slots: &[usize],
        force_last_valid: bool,
    ) -> CoreResult<Tensor> {
        let batch = self.batch;
        let [b, t, ..] = batch.shape;
        let (l, steps) = (self.len, t - 1);
        let for_each_slot = |f: &mut dyn FnMut(usize, bool)| {
            for (bi, &ep_start) in ep_start_slots.iter().enumerate() {
                for slot in 0..l {
                    let idx = bi * steps + offset + slot;
                    let valid = slot >= ep_start
                        && ((force_last_valid && slot + 1 == l)
                            || batch.step_mask.get(idx).copied().unwrap_or(1) != 0);
                    f(idx, valid);
                }
            }
        };
        match *self.action {
            WorldActionConfig::Discrete { num_actions } => {
                let null_idx = num_actions as u32;
                let mut a = Vec::with_capacity(b * l);
                for_each_slot(&mut |idx, valid| {
                    a.push(if valid { batch.actions_discrete[idx] } else { null_idx })
                });
                self.place(Tensor::from_vec(a, [b, l])?)
            }
            WorldActionConfig::Continuous { dim } => {
                let mut a = Vec::with_capacity(b * l * (dim + 1));
                for_each_slot(&mut |idx, valid| {
                    if valid {
                        a.extend_from_slice(&batch.actions_continuous[idx * dim..(idx + 1) * dim]);
                        a.push(1.0);
                    } else {
                        a.extend(std::iter::repeat_n(0.0f32, dim + 1));
                    }
                });
                self.place(Tensor::from_vec(a, [b, l, dim + 1])?)
            }
        }
    }

    /// Extract the optional reward and terminal targets of the last transition.
    pub fn targets(
        &self,
        offset: usize,
        has_rewards: bool,
        has_dones: bool,
    ) -> CoreResult<(Option<Tensor>, Option<Tensor>)> {
        let batch = self.batch;
        let [b, t, ..] = batch.shape;
        let (steps, act_step) = (t - 1, offset + self.len - 1);
        let rew = has_rewards
            .then(|| {
                let r: Vec<f32> = (0..b).map(|bi| batch.rewards[bi * steps + act_step]).collect();
                self.place(Tensor::from_vec(r, [b])?)
            })
            .transpose()?;
        let done = has_dones
            .then(|| {
                let d: Vec<u8> = (0..b).map(|bi| u8::from(batch.dones[bi * steps + act_step] == 1)).collect();
                self.place(Tensor::from_vec(d, [b])?)
            })
            .transpose()?;

        Ok((rew, done))
    }

    /// Walk backwards from the target. A lane stays eligible only while every later transition
    /// is valid. A multi-step chain also isolates boundaries when terminal labels are disabled.
    pub fn self_forcing(
        &self,
        offset: usize,
        sf_steps: usize,
        has_dones: bool,
        init: impl FnOnce(usize, &[usize]) -> CoreResult<Tensor>,
    ) -> CoreResult<Option<SelfForcingChain>> {
        if sf_steps == 0 {
            return Ok(None);
        }
        let batch = self.batch;
        let [b, t, ..] = batch.shape;
        let (steps, l) = (t - 1, self.len);
        let isolate_boundaries = sf_steps > 1;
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
        if !any_valid {
            return Ok(None);
        }
        let first = self.starts(start_off, isolate_boundaries);
        let init_ctx = init(start_off, &first)?;
        let mut actions = Vec::with_capacity(sf_steps);
        actions.push(self.actions(start_off, &first, false)?);
        for off in start_off + 1..offset {
            actions.push(self.actions(off, &self.starts(off, isolate_boundaries), false)?);
        }
        Ok(Some(SelfForcingChain { init_ctx, actions, masks, reset_lanes }))
    }
}

/// Repeat the first frame of the current episode for context slots before its start.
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

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::config::{WorldModelConfig, WorldScale};
    use crate::model::{FlowWorldModel, VelocityOutput};
    use crate::train::test_helpers::mk_seq_batch as mk_batch;
    use folo_core::is_grad_enabled;
    use folo_nn::Module;

    #[test]
    fn unpack_batch_masks_padded_step_mask_and_two_step_sf_and_latent_unclamped() {
        // 1. Padded step_mask -> null tokens for discrete & continuous.
        let batch_d = mk_batch(
            [1, 4, 3, 8, 8],
            vec![0.0; 4 * 3 * 64],
            vec![2, 1, 3],
            Vec::new(),
            0,
            vec![0; 3],
            vec![0, 1, 1],
        );
        let cfg_d = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            3,
            WorldActionConfig::Discrete { num_actions: 5 },
        );
        let ((_, _, act_d, _, _), prev_d) =
            unpack_batch(&batch_d, &cfg_d, 0, false, false, true, Device::Cpu).unwrap();
        assert!(
            prev_d.is_none() && act_d.dims() == [1, 3] && act_d.to_vec::<u32>().unwrap() == vec![5, 1, 3]
        );
        let (_, _, act_d_iso, _, _) =
            unpack_target_step(&batch_d, 0, &cfg_d, false, false, true, Device::Cpu).unwrap();
        assert!(act_d_iso.dims() == [1, 3] && act_d_iso.to_vec::<u32>().unwrap() == vec![5, 1, 3]);

        let batch_c = mk_batch(
            [1, 4, 3, 8, 8],
            vec![0.0; 4 * 3 * 64],
            Vec::new(),
            vec![0.9, -0.8, 0.25, -0.5, 0.1, 0.2],
            2,
            vec![0; 3],
            vec![0, 1, 1],
        );
        let cfg_c =
            WorldModelConfig::new(WorldScale::TinyTest, [8, 8], 3, WorldActionConfig::Continuous { dim: 2 });
        let ((_, _, act_c, _, _), _) =
            unpack_batch(&batch_c, &cfg_c, 0, false, false, false, Device::Cpu).unwrap();
        assert!(
            act_c.dims() == [1, 3, 3]
                && act_c.to_vec::<f32>().unwrap() == vec![0.0, 0.0, 0.0, 0.25, -0.5, 1.0, 0.1, 0.2, 1.0]
        );
        let (_, _, act_c_iso, _, _) =
            unpack_target_step(&batch_c, 0, &cfg_c, false, false, true, Device::Cpu).unwrap();
        assert!(
            act_c_iso.dims() == [1, 3, 3]
                && act_c_iso.to_vec::<f32>().unwrap() == vec![0.0, 0.0, 0.0, 0.25, -0.5, 1.0, 0.1, 0.2, 1.0]
        );

        // 2. Two-step chain preserves terminal target and masks padded lane.
        let plane = 3 * 64;
        let frames: Vec<f32> = (0..10).flat_map(|i| std::iter::repeat_n(i as f32 * 0.1, plane)).collect();
        let mut batch = mk_batch(
            [2, 5, 3, 8, 8],
            frames,
            vec![0, 1, 2, 3, 0, 0, 0, 2],
            Vec::new(),
            0,
            vec![0, 0, 0, 1, 0, 0, 0, 0],
            vec![1, 1, 1, 1, 0, 0, 0, 1],
        );
        batch.rewards = vec![0.0, 0.0, 0.5, -1.0, 0.0, 0.0, 0.0, 1.0];
        let cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [8, 8],
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_reward_done(true);
        let ((x1, ctx, act, rew, done), chain) =
            unpack_batch(&batch, &cfg, 2, true, true, true, Device::Cpu).unwrap();
        let chain = chain.unwrap();
        assert_eq!(chain.masks, vec![vec![1.0, 0.0], vec![1.0, 0.0]]);
        assert_eq!(act.to_vec::<u32>().unwrap(), vec![2, 3, 4, 2]);
        assert_eq!(rew.unwrap().to_vec::<f32>().unwrap(), vec![-1.0, 1.0]);
        assert_eq!(done.unwrap().to_vec::<u8>().unwrap(), vec![1, 0]);
        assert!((x1.to_vec::<f32>().unwrap()[0] - 0.4).abs() < 1e-6);
        let model = FlowWorldModel::new(cfg, &mut Rng::seed(1)).unwrap();
        let sf_ctx = apply_self_forcing(&model, &ctx, &chain, false, &mut Rng::seed(2)).unwrap();
        let (orig, got) = (ctx.to_vec::<f32>().unwrap(), sf_ctx.to_vec::<f32>().unwrap());
        assert!((got[0] - 0.1).abs() < 1e-5 && (got[plane] - 0.1).abs() < 1e-5);
        assert!(
            (got[2 * plane] - orig[2 * plane]).abs() < 1e-6
                && (got[3 * plane] - orig[3 * plane]).abs() < 1e-6
        );

        // 3. Latent Self-Forcing stays unclamped (> 1.0).
        let lat_plane = 4 * 64;
        let lat_b = mk_batch(
            [1, 4, 4, 8, 8],
            vec![2.75; 4 * lat_plane],
            vec![0, 1, 2],
            Vec::new(),
            0,
            vec![0; 3],
            vec![1; 3],
        );
        let lat_cfg = WorldModelConfig::new(
            WorldScale::TinyTest,
            [32, 32],
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_latent_channels(4);
        let ((_, lctx, _, _, _), lchain) =
            unpack_batch(&lat_b, &lat_cfg, 1, false, false, true, Device::Cpu).unwrap();
        let lmodel = FlowWorldModel::new(lat_cfg, &mut Rng::seed(13)).unwrap();
        let lsf =
            apply_self_forcing(&lmodel, &lctx, lchain.as_ref().unwrap(), false, &mut Rng::seed(14)).unwrap();
        assert!((lsf.to_vec::<f32>().unwrap()[lat_plane] - 2.75).abs() < 1e-4);
    }

    #[test]
    fn self_forcing_three_step_chain_feeds_previous_predictions_and_masks_boundaries() {
        type SpyCall = (usize, bool, Vec<Vec<f32>>, Vec<Vec<f32>>);
        struct ShiftAddSpy {
            cfg: WorldModelConfig,
            delta: f32,
            calls: Mutex<Vec<SpyCall>>,
        }
        impl Module for ShiftAddSpy {}
        impl WorldModel for ShiftAddSpy {
            fn config(&self) -> &WorldModelConfig {
                &self.cfg
            }
            fn predict_velocity(
                &self,
                x_t: &Tensor,
                context: &Tensor,
                _: &Tensor,
                _: &Tensor,
                action: &Tensor,
            ) -> Result<VelocityOutput> {
                let (b, c_z, h, w) = x_t.dims4()?;
                let (l, plane) = (self.cfg.context_len, c_z * h * w);
                let cv = context.to_vec::<f32>()?;
                let ctx_slots = (0..b).map(|bi| (0..l).map(|s| cv[(bi * l + s) * plane]).collect()).collect();
                let av = action.to_vec::<f32>()?;
                let stride = av.len() / b;
                let act_slots = (0..b).map(|bi| av[bi * stride..(bi + 1) * stride].to_vec()).collect();
                self.calls.lock().unwrap().push((b, is_grad_enabled(), ctx_slots, act_slots));
                let target = context.narrow(1, c_z * (l - 1), c_z)?.add_scalar(self.delta)?;
                Ok(VelocityOutput {
                    velocity: target.sub(x_t)?,
                    reward: None,
                    done_logits: None,
                    memory_out: None,
                })
            }
        }

        let (l, k, t, steps, plane) = (4usize, 3usize, 8usize, 7usize, 3 * 64);
        let frames: Vec<f32> = (0..3)
            .flat_map(|bi| {
                (0..t)
                    .flat_map(move |fi| std::iter::repeat_n(-0.5 + bi as f32 * 0.2 + fi as f32 * 0.05, plane))
            })
            .collect();
        let batch = mk_batch(
            [3, t, 3, 8, 8],
            frames,
            Vec::new(),
            vec![0.25f32; 3 * steps * 2],
            2,
            vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
            vec![1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        );
        let cfg =
            WorldModelConfig::new(WorldScale::TinyTest, [8, 8], l, WorldActionConfig::Continuous { dim: 2 });
        let ((_, ctx, act, _, _), chain) =
            unpack_batch(&batch, &cfg, k, false, false, true, Device::Cpu).unwrap();
        let chain = chain.unwrap();
        assert_eq!(chain.masks, vec![vec![1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0], vec![1.0, 1.0, 1.0]]);
        assert_eq!(chain.reset_lanes, vec![vec![], vec![2], vec![]]);

        let spy = ShiftAddSpy { cfg: cfg.clone(), delta: 0.1, calls: Mutex::new(Vec::new()) };
        let sf_ctx = apply_self_forcing(&spy, &ctx, &chain, false, &mut Rng::seed(21)).unwrap();
        let calls = spy.calls.lock().unwrap().clone();
        assert_eq!(
            calls.iter().map(|c| (c.0, c.1)).collect::<Vec<_>>(),
            vec![(1, false), (1, false), (3, false)]
        );

        let f2_5 = -0.5 + 0.4 + 0.25;
        assert!(calls[2].2[2].iter().all(|&v| (v - f2_5).abs() < 1e-6));
        assert_eq!(calls[2].3[2], vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 1.0]);
        let (orig, got) = (ctx.to_vec::<f32>().unwrap(), sf_ctx.to_vec::<f32>().unwrap());
        let f0_3 = -0.5 + 0.15;
        assert!(
            (got[0] - orig[0]).abs() < 1e-6
                && (got[plane] - (f0_3 + 0.1)).abs() < 1e-5
                && (got[2 * plane] - (f0_3 + 0.2)).abs() < 1e-5
                && (got[3 * plane] - (f0_3 + 0.3)).abs() < 1e-5
        );

        // Pre-reset isolation: mutating pre-reset frames/actions on lane 2 leaves k=2 and sf_ctx identical.
        let mut perturbed = batch;
        for fi in 0..5 {
            perturbed.frames[(2 * t + fi) * plane..(2 * t + fi + 1) * plane].fill(-0.99);
        }
        perturbed.actions_continuous[2 * steps * 2..2 * steps * 2 + 10].fill(-0.77);
        let ((_, ctx_p, act_p, _, _), chain_p) =
            unpack_batch(&perturbed, &cfg, k, false, false, true, Device::Cpu).unwrap();
        let spy_p = ShiftAddSpy { cfg, delta: 0.1, calls: Mutex::new(Vec::new()) };
        let sf_ctx_p =
            apply_self_forcing(&spy_p, &ctx_p, chain_p.as_ref().unwrap(), false, &mut Rng::seed(21)).unwrap();
        let calls_p = spy_p.calls.lock().unwrap();
        assert_eq!((&calls_p[2].2[2], &calls_p[2].3[2]), (&calls[2].2[2], &calls[2].3[2]));
        assert_eq!(act_p.to_vec::<f32>().unwrap(), act.to_vec::<f32>().unwrap());
        assert_eq!(&sf_ctx_p.to_vec::<f32>().unwrap()[2 * l * plane..], &got[2 * l * plane..]);
    }
}
