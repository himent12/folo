//! Truncated BPTT microbatch unrolling and perception-reusing BPTT Self-Forcing for
//! [`super::super::OmniTrainer`].

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::SequenceBatch;
use folo_world::apply_context_noise;

use super::{
    PrevN3Cache, UnpackedOmniStep, extract_step_boxes, interior_ep_start_slots, pack_action_window,
    push_context_frames,
};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};
use crate::model::{FoloOmniModel, OmniPerceptionContext, OmniVelocityOpts};
use crate::objective::{OmniLossTensors, OmniObjective, StepPerceptionReuse};

/// Per-microbatch options for [`compute_omni_bptt_microbatch`].
#[derive(Debug, Clone, Copy)]
pub(in crate::train) struct OmniBpttOptions {
    pub bptt_steps: usize,
    pub has_rewards: bool,
    pub has_dones: bool,
    pub use_boxes: bool,
    pub self_forcing_prob: f32,
    pub context_noise_std: f32,
    pub o2m_w: f32,
    pub det_loss_scale: f32,
    pub device: Device,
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

struct PrevBpttStep {
    ctx: Tensor,
    act: Tensor,
    h_in: Option<Tensor>,
    perception_reuse: Option<StepPerceptionReuse>,
}

/// Unroll `opts.bptt_steps` consecutive steps over `batch`, threading `SpatialMemoryCell`'s
/// recurrent state through autograd, applying optional per-lane BPTT Self-Forcing (reusing
/// detached clean `OmniPerceptionContext` / `prev_n3` and skipping `OmniRewardDoneHead`) and
/// Diffusion Forcing, and returning on-device averaged `(total_tensor, packed_loss_tensors)`
/// with ZERO mid-step GPU→CPU syncs.
pub(in crate::train) fn compute_omni_bptt_microbatch(
    objective: &OmniObjective,
    model: &FoloOmniModel,
    teacher: Option<&FoloOmniModel>,
    batch: &SequenceBatch,
    opts: OmniBpttOptions,
    rng: &mut Rng,
) -> Result<(Tensor, OmniLossTensors)> {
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
    let mut prev_step: Option<PrevBpttStep> = None;
    let mut prev_live_reuse: Option<StepPerceptionReuse> = None;
    let mut prev_sf_n3: Option<PrevN3Cache> = None;
    let mut prev_has_sf = false;

    let mut total_tensor: Option<Tensor> = None;
    let mut all_known_finite = true;
    let mut sum_flow: Option<Tensor> = None;
    let mut sum_perc: Option<Tensor> = None;
    let mut sum_straight: Option<Tensor> = None;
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

        let mut step_prev_n3_holder: Option<(Tensor, Vec<bool>)> = None;
        if k > 0 {
            let prev_act_step = (k - 1) + mcfg.context_len - 1;
            let boundary_lanes = if let Some(prev) = prev_step.take() {
                let (selected_lanes, bnd_lanes) = select_bptt_sf_and_boundary_lanes(
                    batch,
                    b,
                    steps,
                    prev_act_step,
                    opts.self_forcing_prob,
                    rng,
                );
                if !selected_lanes.is_empty() || prev_has_sf {
                    let (next_ctx, next_n3) = apply_bptt_self_forcing(
                        model,
                        &step_data.ctx,
                        &prev.ctx,
                        &prev.act,
                        prev.h_in.as_ref(),
                        prev.perception_reuse.as_ref(),
                        prev_sf_n3.as_ref(),
                        &selected_lanes,
                        &bnd_lanes,
                        k + 1 < bptt_steps,
                        rng,
                    )?;
                    step_data.ctx = next_ctx;
                    prev_sf_n3 = next_n3;
                    if !selected_lanes.is_empty() {
                        prev_has_sf = true;
                    } else if bnd_lanes.len() == b {
                        prev_has_sf = false;
                    }
                } else {
                    prev_sf_n3 = None;
                }
                bnd_lanes
            } else {
                collect_bptt_boundary_lanes(batch, b, steps, prev_act_step)
            };

            if let Some(prev_r) = prev_live_reuse.take()
                && opts.context_noise_std == 0.0
                && mcfg.context_len >= 2
            {
                let mut mask = prev_r.clean_lanes;
                for &bnd in &boundary_lanes {
                    if let Some(slot) = mask.get_mut(bnd as usize) {
                        *slot = false;
                    }
                }
                if mask.iter().any(|&ok| ok) {
                    step_prev_n3_holder = Some((prev_r.live_n3, mask));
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

        let want_reuse = k + 1 < bptt_steps && opts.context_noise_std == 0.0 && mcfg.object_prior;
        let prev_n3_arg = step_prev_n3_holder.as_ref().map(|(t, m)| (t, m.as_slice()));
        let (lt, h_next, step_reuse) = objective.compute_joint_step_tensors_with_reuse(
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
            opts.det_loss_scale,
            prev_n3_arg,
            want_reuse,
            rng,
        )?;

        if k + 1 < bptt_steps {
            if sf_active {
                let live_copy = step_reuse.as_ref().map(|r| StepPerceptionReuse {
                    ctx: None,
                    live_n3: r.live_n3.clone(),
                    clean_lanes: r.clean_lanes.clone(),
                });
                prev_step = Some(PrevBpttStep {
                    ctx: step_data.ctx,
                    act: step_data.act,
                    h_in: h_in_detached,
                    perception_reuse: step_reuse,
                });
                prev_live_reuse = live_copy;
            } else {
                prev_live_reuse = step_reuse;
            }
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

        all_known_finite &= lt.known_finite;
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
            acc_opt(&mut sum_straight, lt.straightness)?;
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
    with_autocast(false, || -> Result<(Tensor, OmniLossTensors)> {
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
            known_finite: all_known_finite,
            flow: scale(sum_flow)?,
            perceptual: scale(sum_perc)?,
            straightness: scale(sum_straight)?,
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
    })
}

fn collect_bptt_boundary_lanes(
    batch: &SequenceBatch,
    b: usize,
    steps: usize,
    prev_act_step: usize,
) -> Vec<u32> {
    let has_step_mask = batch.step_mask.len() >= b * steps;
    let has_dones = batch.dones.len() >= b * steps;
    let mut boundaries = Vec::new();
    for bi in 0..b {
        let prev_idx = bi * steps + prev_act_step;
        let step_ok = !has_step_mask || batch.step_mask[prev_idx] != 0;
        let not_done = !has_dones || batch.dones[prev_idx] == 0;
        if !(step_ok && not_done) {
            boundaries.push(bi as u32);
        }
    }
    boundaries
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

fn select_pctx_no_grad(
    ctx: &OmniPerceptionContext,
    lanes: &[u32],
    batch: usize,
    device: Device,
) -> Result<OmniPerceptionContext> {
    if lanes.len() == batch && lanes.iter().enumerate().all(|(i, &l)| l as usize == i) {
        return Ok(ctx.clone());
    }
    let idx_cpu = Tensor::from_slice(lanes, [lanes.len()])?;
    let idx = if device.is_cpu() { idx_cpu } else { idx_cpu.to_device(device)? };
    Ok(OmniPerceptionContext {
        n3: ctx.n3.index_select(0, &idx)?,
        n4: ctx.n4.index_select(0, &idx)?,
        n5: ctx.n5.index_select(0, &idx)?,
        s3: ctx.s3.index_select(0, &idx)?,
        s4: ctx.s4.index_select(0, &idx)?,
        s5: ctx.s5.index_select(0, &idx)?,
        delta_n3: ctx.delta_n3.index_select(0, &idx)?,
        scene_vec: ctx.scene_vec.index_select(0, &idx)?,
    })
}

fn merge_pctx_no_grad(
    clean_ctx: &OmniPerceptionContext,
    dirty_ctx: &OmniPerceptionContext,
    merge_idx: &Tensor,
) -> Result<OmniPerceptionContext> {
    let join = |a: &Tensor, b: &Tensor| -> Result<Tensor> {
        let b_c = if b.dtype() == a.dtype() { b.clone() } else { b.to_dtype(a.dtype())? };
        Ok(Tensor::cat(&[a.clone(), b_c], 0)?.index_select(0, merge_idx)?)
    };
    Ok(OmniPerceptionContext {
        n3: join(&clean_ctx.n3, &dirty_ctx.n3)?,
        n4: join(&clean_ctx.n4, &dirty_ctx.n4)?,
        n5: join(&clean_ctx.n5, &dirty_ctx.n5)?,
        s3: join(&clean_ctx.s3, &dirty_ctx.s3)?,
        s4: join(&clean_ctx.s4, &dirty_ctx.s4)?,
        s5: join(&clean_ctx.s5, &dirty_ctx.s5)?,
        delta_n3: join(&clean_ctx.delta_n3, &dirty_ctx.delta_n3)?,
        scene_vec: join(&clean_ctx.scene_vec, &dirty_ctx.scene_vec)?,
    })
}

/// Resolve [`OmniPerceptionContext`] for `selected_lanes` inside `no_grad()`, reusing clean rows
/// from the previous BPTT step's detached perception context (when `context_noise_std == 0.0` and
/// `tau == 0.0`) or cached `prev_n3` across BPTT Self-Forcing steps.
#[allow(clippy::too_many_arguments)]
fn resolve_bptt_sf_perception(
    model: &FoloOmniModel,
    in_ctx: &Tensor,
    prev_reuse: Option<&StepPerceptionReuse>,
    prev_sf_n3: Option<&PrevN3Cache>,
    selected_lanes: &[u32],
    batch: usize,
    device: Device,
) -> Result<OmniPerceptionContext> {
    let l = model.config().context_len;
    if let Some(reuse) = prev_reuse
        && let Some(ref reuse_ctx) = reuse.ctx
    {
        let mut clean_lanes = Vec::with_capacity(selected_lanes.len());
        let mut dirty_pos = Vec::new();
        let mut dirty_lanes = Vec::new();
        for (pos, &lane) in selected_lanes.iter().enumerate() {
            if reuse.clean_lanes.get(lane as usize).copied().unwrap_or(false) {
                clean_lanes.push(lane);
            } else {
                dirty_pos.push(pos as u32);
                dirty_lanes.push(lane);
            }
        }
        if dirty_lanes.is_empty() {
            return select_pctx_no_grad(reuse_ctx, selected_lanes, batch, device);
        }
        if !clean_lanes.is_empty() {
            let clean_pctx = select_pctx_no_grad(reuse_ctx, &clean_lanes, batch, device)?;
            let d_cpu = Tensor::from_slice(&dirty_pos, [dirty_pos.len()])?;
            let d_idx = if device.is_cpu() { d_cpu } else { d_cpu.to_device(device)? };
            let dirty_in_ctx = in_ctx.index_select(0, &d_idx)?;
            let dirty_prev_n3 = if l >= 2 {
                prev_sf_n3.map(|c| c.gather_for_lanes(&dirty_lanes, device)).transpose()?.flatten()
            } else {
                None
            };
            let dirty_pctx =
                model.extract_perception_context_with_prev_n3(&dirty_in_ctx, dirty_prev_n3.as_ref())?;

            let n_clean = clean_lanes.len();
            let mut merge = Vec::with_capacity(selected_lanes.len());
            let mut c_i = 0u32;
            let mut d_i = 0u32;
            for &lane in selected_lanes {
                if reuse.clean_lanes.get(lane as usize).copied().unwrap_or(false) {
                    merge.push(c_i);
                    c_i += 1;
                } else {
                    merge.push(n_clean as u32 + d_i);
                    d_i += 1;
                }
            }
            let m_cpu = Tensor::from_slice(&merge, [merge.len()])?;
            let m_idx = if device.is_cpu() { m_cpu } else { m_cpu.to_device(device)? };
            return merge_pctx_no_grad(&clean_pctx, &dirty_pctx, &m_idx);
        }
    }

    let cached_prev_n3 = if l >= 2 {
        prev_sf_n3.map(|c| c.gather_for_lanes(selected_lanes, device)).transpose()?.flatten()
    } else {
        None
    };
    model.extract_perception_context_with_prev_n3(in_ctx, cached_prev_n3.as_ref())
}

#[allow(clippy::too_many_arguments)]
fn apply_bptt_self_forcing(
    model: &FoloOmniModel,
    gt_ctx: &Tensor,
    prev_ctx: &Tensor,
    prev_act: &Tensor,
    prev_h_in: Option<&Tensor>,
    prev_reuse: Option<&StepPerceptionReuse>,
    prev_sf_n3: Option<&PrevN3Cache>,
    selected_lanes: &[u32],
    boundary_lanes: &[u32],
    want_next_n3: bool,
    rng: &mut Rng,
) -> Result<(Tensor, Option<PrevN3Cache>)> {
    let (b, cc, h, w) = gt_ctx.dims4()?;
    let k_sel = selected_lanes.len();
    let cfg = model.config();
    let l = cfg.context_len;
    let c_z = cfg.latent_channels;
    debug_assert_eq!(cc, c_z * l);
    let device = gt_ctx.device();

    let _ng = no_grad();
    let (next_last, next_n3_cache) = if k_sel == 0 {
        let gt_last = with_autocast(false, || -> Result<Tensor> {
            let gt_last = gt_ctx.narrow(1, c_z * (l - 1), c_z)?;
            Ok(if gt_last.dtype() == DType::F32 { gt_last } else { gt_last.to_dtype(DType::F32)? })
        })?;
        (gt_last, None)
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

        let pctx = if model.object_prior.is_some() {
            Some(resolve_bptt_sf_perception(
                model,
                &in_ctx,
                prev_reuse,
                prev_sf_n3,
                selected_lanes,
                b,
                device,
            )?)
        } else {
            None
        };
        let pred = model.predict_velocity_omni_opts(
            &z0,
            &in_ctx,
            &t_zero,
            &tau_zero,
            &in_act,
            in_h.as_ref(),
            pctx.as_ref(),
            OmniVelocityOpts { emit_future: false, compute_reward_done: false },
        )?;
        let next_cache = if want_next_n3 && l >= 2 {
            pctx.map(|c| PrevN3Cache::from_selected(c.n3, selected_lanes, boundary_lanes, b))
        } else {
            None
        };

        let frame = with_autocast(false, || -> Result<Tensor> {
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
        })?;
        (frame, next_cache)
    };

    let out_ctx = with_autocast(false, || -> Result<Tensor> {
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
    })?;
    Ok((out_ctx, next_n3_cache))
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
    use crate::config::OmniScale;
    use folo_world::WorldActionConfig;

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

        let prev_slot0 = Tensor::full([2, 3, 32, 32], 0.1);
        let prev_slot1 = Tensor::full([2, 3, 32, 32], 0.75);
        let prev_ctx = Tensor::cat(&[prev_slot0, prev_slot1], 1).unwrap();
        let gt_slot0 = Tensor::full([2, 3, 32, 32], -0.5);
        let gt_slot1 = Tensor::full([2, 3, 32, 32], -0.25);
        let gt_ctx = Tensor::cat(&[gt_slot0, gt_slot1], 1).unwrap();
        let prev_act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();

        let (out, _) = apply_bptt_self_forcing(
            &model,
            &gt_ctx,
            &prev_ctx,
            &prev_act,
            None,
            None,
            None,
            &[0],
            &[1],
            false,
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

    #[test]
    fn bptt_sf_perception_reuse_skips_o2o_saliency_in_eval_mode_while_preserving_n3_reuse() {
        use crate::objective::OmniObjectiveConfig;
        use folo_data::world::FrameBox;
        use folo_nn::Module;
        use folo_vision::model::HeadMode;

        let mcfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            2,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        )
        .with_o2o_head(true)
        .with_object_prior(true)
        .with_reward_done(false);
        let model = FoloOmniModel::new(mcfg, &mut Rng::seed(731)).unwrap();
        // Perturb O2O classification weights so O2O and O2M saliency maps differ noticeably.
        {
            let _ng = no_grad();
            let mut prng = Rng::seed(732);
            for (name, p) in model.named_parameters() {
                if name.contains("detect_head.o2o.") {
                    p.copy_from(&Tensor::randn(p.dims(), 0.0, 1.5, &mut prng)).unwrap();
                }
            }
        }

        let mut drng = Rng::seed(733);
        let x1 = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut drng);
        let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut drng);
        let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
        let boxes = vec![
            vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.25, h: 0.25 }],
            vec![FrameBox { class_id: 1, cx: 0.4, cy: 0.6, w: 0.25, h: 0.25 }],
        ];
        let objective = OmniObjective::new(OmniObjectiveConfig {
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            det_loss_weight: 1.0,
            future_feat_weight: 0.0,
            future_det_weight: 0.0,
            temporal_det_weight: 0.0,
            ..OmniObjectiveConfig::default()
        })
        .unwrap();

        // 1. Eval mode on an O2O model: `cur_head_opt` emits O2O saliency, so `StepPerceptionReuse`
        //    MUST omit `ctx` (forcing `resolve_bptt_sf_perception` to compute exact O2M saliency)
        //    while keeping `live_n3` available for independent reuse!
        model.eval();
        assert_eq!(model.detect_head.head_mode(), HeadMode::O2o);
        let (_, _, reuse_eval) = objective
            .compute_joint_step_tensors_with_reuse(
                &model,
                None,
                &x1,
                &ctx,
                &act,
                None,
                None,
                Some(&boxes),
                None,
                None,
                0.5,
                1.0,
                None,
                true,
                &mut Rng::seed(734),
            )
            .unwrap();
        let reuse_eval = reuse_eval.expect("eval step must still emit live_n3 reuse");
        assert!(
            reuse_eval.ctx.is_none(),
            "eval-mode O2O step must not cache O2O saliency in StepPerceptionReuse::ctx"
        );
        let expected_n3 = model.encode_frame_n3(&ctx.narrow(1, 3, 3).unwrap()).unwrap();
        let got_n3: Vec<u32> =
            reuse_eval.live_n3.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        let want_n3: Vec<u32> = expected_n3.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        assert_eq!(got_n3, want_n3, "live_n3 must remain exact and reusable in eval mode");

        let ref_o2m = model.extract_perception_context(&ctx).unwrap();
        let sf_pctx_eval =
            resolve_bptt_sf_perception(&model, &ctx, Some(&reuse_eval), None, &[0, 1], 2, Device::Cpu)
                .unwrap();
        let sf_s3: Vec<u32> =
            sf_pctx_eval.s3.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        let ref_s3: Vec<u32> = ref_o2m.s3.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        assert_eq!(sf_s3, ref_s3, "BPTT SF perception must use O2M saliency even when model is in eval mode");

        // Confirm O2O saliency genuinely differed from O2M saliency so this test is non-vacuous.
        let (_, _, o2o_cls_maps) = model.forward_vision(&ctx.narrow(1, 3, 3).unwrap()).unwrap();
        let o2o_s3 = o2o_cls_maps[0].sigmoid().unwrap().to_vec::<f32>().unwrap();
        let o2m_s3 = ref_o2m.s3.to_vec::<f32>().unwrap();
        let max_o2o_diff = o2o_s3.iter().zip(&o2m_s3).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_o2o_diff > 1e-3, "expected O2O vs O2M saliency to differ, got max_diff={max_o2o_diff}");

        // 2. Train mode on the same O2O model: `cur_head_opt` emits O2M saliency, so `ctx` IS cached.
        model.train();
        let (_, _, reuse_train) = objective
            .compute_joint_step_tensors_with_reuse(
                &model,
                None,
                &x1,
                &ctx,
                &act,
                None,
                None,
                Some(&boxes),
                None,
                None,
                0.5,
                1.0,
                None,
                true,
                &mut Rng::seed(734),
            )
            .unwrap();
        let reuse_train = reuse_train.expect("train step must emit perception reuse");
        assert!(reuse_train.ctx.is_some(), "train-mode O2M saliency must be cached for BPTT SF reuse");
        let sf_pctx_train =
            resolve_bptt_sf_perception(&model, &ctx, Some(&reuse_train), None, &[0, 1], 2, Device::Cpu)
                .unwrap();
        let sf_train_s3: Vec<u32> =
            sf_pctx_train.s3.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect();
        assert_eq!(
            sf_train_s3, ref_s3,
            "cached train-mode O2M saliency must match extract_perception_context"
        );
    }
}
