//! Truncated BPTT microbatch unrolling and perception-reusing BPTT Self-Forcing for
//! [`super::super::OmniTrainer`].

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::SequenceBatch;
use folo_world::apply_context_noise;

use super::occlusion::SustainedOcclusionState;
use super::{
    PrevN3Cache, UnpackedOmniStep, extract_step_boxes, interior_ep_start_slots, merge_rows_at_lanes,
    pack_action_window, push_context_frames, u32_idx_on,
};
use crate::config::OmniModelConfig;
use crate::error::{Result, ensure_omni};
use crate::model::ops::match_dtype;
use crate::model::{FoloOmniModel, OmniPerceptionContext, OmniVelocityOpts};
use crate::objective::{
    OmniLossTensors, OmniObjective, SpanOcclusionOverride, StepPerceptionReuse, apply_current_action_dropout,
};
use crate::train::teacher::FrozenVisionTeacher;

/// Per-microbatch options for [`compute_omni_bptt_microbatch`].
#[derive(Debug, Clone, Copy)]
pub(in crate::train) struct OmniBpttOptions {
    pub bptt_steps: usize,
    pub has_rewards: bool,
    pub has_dones: bool,
    pub use_boxes: bool,
    pub self_forcing_prob: f32,
    pub self_forcing_action_drop_prob: f32,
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
    ensure_omni!(
        c == c_z && t > l + step_offset,
        "SequenceBatch shape {:?} incompatible with latent_channels={c_z}, context_len={l}, step_offset={step_offset}",
        batch.shape
    );
    ensure_omni!(!batch.frames.is_empty(), "OmniTrainer requires float frames (`u8_frames = false`)");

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
    vision_teacher: Option<&FrozenVisionTeacher>,
    batch: &SequenceBatch,
    opts: OmniBpttOptions,
    rng: &mut Rng,
) -> Result<(Tensor, OmniLossTensors, u64, u64)> {
    let bptt_steps = opts.bptt_steps;
    let device = opts.device;
    let mcfg = model.config();
    let [b, t, _, _, _] = batch.shape;
    let need_t = mcfg.context_len + bptt_steps;
    ensure_omni!(
        t >= need_t,
        "SequenceBatch temporal length {t} < context_len ({}) + bptt_steps ({bptt_steps}) = {need_t}",
        mcfg.context_len
    );

    let steps = t - 1;
    let sf_active = opts.self_forcing_prob > 0.0;
    let mut occ_state =
        SustainedOcclusionState::sample(batch, mcfg, objective.config(), bptt_steps, opts.use_boxes, rng);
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
    let mut sum_ap: Option<Tensor> = None;
    let mut pseudo_boxes_generated = 0u64;
    let mut self_forcing_replacements = 0u64;
    // Reuse step `k`'s resolved `(next_boxes, next_is_pseudo)` as step `k + 1`'s `(cur_boxes, cur_is_pseudo)`
    // because slot `l - 1` of step `k + 1`'s clean context is identical to step `k`'s clean `x1`.
    type CarrySlotBoxes = (Option<Vec<Vec<folo_data::world::FrameBox>>>, Option<Vec<bool>>);
    let mut prev_next_boxes: Option<CarrySlotBoxes> = None;

    for k in 0..bptt_steps {
        let mut step_data =
            unpack_bptt_step(batch, k, mcfg, opts.has_rewards, opts.has_dones, opts.use_boxes, device)?;
        let (step_cur_is_pseudo, step_next_is_pseudo, step_pseudo_weight) = if let Some(vt) = vision_teacher
            && vt.config().enabled
        {
            let (cur_pseudo, next_pseudo, gen_count) =
                if let Some((cached_cur, cached_cur_pseudo)) = prev_next_boxes.take() {
                    step_data.cur_boxes = cached_cur;
                    let (next_boxes, next_pseudo, next_gen) = vt.resolve_single_slot_boxes(
                        &step_data.x1,
                        step_data.next_boxes.take(),
                        mcfg.num_classes,
                    )?;
                    step_data.next_boxes = next_boxes;
                    (cached_cur_pseudo, next_pseudo, next_gen)
                } else {
                    let c_last_clean = step_data.ctx.narrow(1, 3 * (mcfg.context_len - 1), 3)?;
                    let resolved = vt.resolve_step_boxes(
                        &c_last_clean,
                        &step_data.x1,
                        step_data.cur_boxes.take(),
                        step_data.next_boxes.take(),
                        mcfg.num_classes,
                    )?;
                    step_data.cur_boxes = resolved.cur_boxes;
                    step_data.next_boxes = resolved.next_boxes;
                    (resolved.cur_is_pseudo, resolved.next_is_pseudo, resolved.pseudo_boxes_generated)
                };
            pseudo_boxes_generated = pseudo_boxes_generated.saturating_add(gen_count);
            if k + 1 < bptt_steps {
                prev_next_boxes = Some((step_data.next_boxes.clone(), next_pseudo.clone()));
            }
            (cur_pseudo, next_pseudo, vt.config().pseudo_label_weight)
        } else {
            (None, None, 1.0)
        };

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
                    let (next_ctx, next_n3, used_act_full) = apply_bptt_self_forcing(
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
                        opts.self_forcing_action_drop_prob,
                        rng,
                    )?;
                    step_data.ctx = next_ctx;
                    if opts.self_forcing_action_drop_prob > 0.0 && mcfg.context_len >= 2 {
                        step_data.act = super::advance_carried_action_window(
                            &used_act_full,
                            &step_data.act,
                            &bnd_lanes,
                            &mcfg.action,
                            b,
                            mcfg.context_len,
                            device,
                        )?;
                    }
                    prev_sf_n3 = next_n3;
                    if !selected_lanes.is_empty() {
                        self_forcing_replacements =
                            self_forcing_replacements.saturating_add(selected_lanes.len() as u64);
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
            if let Some(ref mut occ) = occ_state
                && !boundary_lanes.is_empty()
            {
                occ.on_boundaries(&boundary_lanes);
            }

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

        let mut cur_det_valid_holder: Option<Vec<bool>> = None;
        if let Some(ref occ) = occ_state {
            let (masked_ctx, modified, c_last_masked) = occ.mask_step_context(&step_data.ctx, k)?;
            if modified.iter().any(|&m| m) {
                step_data.ctx = masked_ctx;
                if let Some((_, ref mut mask)) = step_prev_n3_holder {
                    for (bi, &m) in modified.iter().enumerate() {
                        if m {
                            mask[bi] = false;
                        }
                    }
                }
                if step_prev_n3_holder.as_ref().is_some_and(|(_, m)| !m.iter().any(|&ok| ok)) {
                    step_prev_n3_holder = None;
                }
            }
            if c_last_masked.iter().any(|&m| m) {
                cur_det_valid_holder = Some(c_last_masked.iter().map(|&m| !m).collect());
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
        let span_x1_holder = occ_state.as_ref().map(|occ| (occ.step_x1_rects(k).0, occ.pixel_fill()));
        let span_override = span_x1_holder.as_ref().map(|(rects, fill)| SpanOcclusionOverride {
            x1_rects: rects.as_slice(),
            pixel_fill: *fill,
            causal_memory_carry: k + 1 < bptt_steps && mcfg.memory_channels > 0,
            cur_det_valid_lanes: cur_det_valid_holder.as_deref(),
        });
        let (lt, h_next, step_reuse) = objective.compute_joint_step_tensors_with_reuse_and_span(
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
            step_cur_is_pseudo.as_deref(),
            step_next_is_pseudo.as_deref(),
            step_pseudo_weight,
            prev_n3_arg,
            want_reuse,
            span_override.as_ref(),
            rng,
        )?;

        let cue_ctx_for_gap = (k == 0 && occ_state.is_some()).then(|| step_data.ctx.clone());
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
                    let act_step = k + mcfg.context_len - 1;
                    let mut h_masked = mask_boundary_lanes(h_cur, batch, b, steps, act_step, device)?;
                    if k == 0
                        && let (Some(occ), Some(cue_ctx)) = (&occ_state, &cue_ctx_for_gap)
                    {
                        let bnd = collect_bptt_boundary_lanes(batch, b, steps, act_step);
                        h_masked = occ.apply_detached_gap_carry(model, cue_ctx, h_masked, &bnd, device)?;
                    }
                    Some(h_masked)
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
            acc_opt(&mut sum_ap, lt.action_prior)?;
            total_tensor = Some(match total_tensor.take() {
                Some(prev) => prev.add(&lt.total)?,
                None => lt.total,
            });
            Ok(())
        })?;
    }

    let inv_k = 1.0f32 / (bptt_steps as f32);
    with_autocast(false, || -> Result<(Tensor, OmniLossTensors, u64, u64)> {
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
            action_prior: scale(sum_ap)?,
            temporal_prior: None,
        };
        Ok((avg_tot, packed, pseudo_boxes_generated, self_forcing_replacements))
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
    let idx = u32_idx_on(lanes, device)?;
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
            let d_idx = u32_idx_on(&dirty_pos, device)?;
            let dirty_in_ctx = in_ctx.index_select(0, &d_idx)?;
            let dirty_prev_n3 = if l >= 2 {
                prev_sf_n3.map(|c| c.gather_for_lanes(&dirty_lanes, device)).transpose()?.flatten()
            } else {
                None
            };
            let dirty_pctx =
                model.extract_perception_context_with_prev_n3(&dirty_in_ctx, dirty_prev_n3.as_ref())?;

            let n_clean = clean_lanes.len() as u32;
            let (mut c_i, mut d_i) = (0u32, 0u32);
            let merge: Vec<u32> = selected_lanes
                .iter()
                .map(|&lane| {
                    if reuse.clean_lanes.get(lane as usize).copied().unwrap_or(false) {
                        let out = c_i;
                        c_i += 1;
                        out
                    } else {
                        let out = n_clean + d_i;
                        d_i += 1;
                        out
                    }
                })
                .collect();
            return merge_pctx_no_grad(&clean_pctx, &dirty_pctx, &u32_idx_on(&merge, device)?);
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
    sf_action_drop_prob: f32,
    rng: &mut Rng,
) -> Result<(Tensor, Option<PrevN3Cache>, Tensor)> {
    let (b, cc, h, w) = gt_ctx.dims4()?;
    let k_sel = selected_lanes.len();
    let cfg = model.config();
    let l = cfg.context_len;
    let c_z = cfg.latent_channels;
    debug_assert_eq!(cc, c_z * l);
    let device = gt_ctx.device();

    let _ng = no_grad();
    let (next_last, next_n3_cache, used_act_full) = if k_sel == 0 {
        let gt_last =
            with_autocast(false, || match_dtype(&gt_ctx.narrow(1, c_z * (l - 1), c_z)?, DType::F32))?;
        (gt_last, None, prev_act.clone())
    } else {
        let all_selected = k_sel == b;
        let (in_ctx, in_act, in_h) = if all_selected {
            (prev_ctx.clone(), prev_act.clone(), prev_h_in.cloned())
        } else {
            let sel_idx = u32_idx_on(selected_lanes, device)?;
            (
                prev_ctx.index_select(0, &sel_idx)?,
                prev_act.index_select(0, &sel_idx)?,
                prev_h_in.map(|hm| hm.index_select(0, &sel_idx)).transpose()?,
            )
        };

        let t_zero = Tensor::zeros_with([k_sel], DType::F32, device)?;
        let tau_zero = Tensor::zeros_with([k_sel], DType::F32, device)?;
        let z0 = Tensor::randn_on([k_sel, c_z, h, w], 0.0, 1.0, DType::F32, device, rng)?;
        let in_act =
            apply_current_action_dropout(&in_act, &cfg.action, k_sel, l, sf_action_drop_prob, device, rng)?;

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
            let v_f32 = match_dtype(&pred.velocity, DType::F32)?;
            let x_self = if cfg.latent_space { z0.add(&v_f32)? } else { z0.add(&v_f32)?.clamp(-1.0, 1.0)? };
            if all_selected {
                Ok(x_self)
            } else {
                let gt_last_f32 = match_dtype(&gt_ctx.narrow(1, c_z * (l - 1), c_z)?, DType::F32)?;
                merge_rows_at_lanes(gt_last_f32, x_self, selected_lanes, b, device)
            }
        })?;
        let used_full = if sf_action_drop_prob > 0.0 && l >= 2 {
            if all_selected {
                in_act
            } else {
                let base = super::align_action_flag_width(prev_act, &in_act, &cfg.action, device)?;
                merge_rows_at_lanes(base, in_act, selected_lanes, b, device)?
            }
        } else {
            prev_act.clone()
        };
        (frame, next_cache, used_full)
    };

    let out_ctx = with_autocast(false, || -> Result<Tensor> {
        if l == 1 {
            return Ok(next_last);
        }
        let prev_tail_f32 = match_dtype(&prev_ctx.narrow(1, c_z, c_z * (l - 1))?, DType::F32)?;
        let shifted = Tensor::cat(&[prev_tail_f32, next_last], 1)?;

        if boundary_lanes.is_empty() {
            Ok(shifted)
        } else if boundary_lanes.len() == b {
            match_dtype(gt_ctx, DType::F32)
        } else {
            let bnd_gt =
                match_dtype(gt_ctx, DType::F32)?.index_select(0, &u32_idx_on(boundary_lanes, device)?)?;
            merge_rows_at_lanes(shifted, bnd_gt, boundary_lanes, b, device)
        }
    })?;
    Ok((out_ctx, next_n3_cache, used_act_full))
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
    use crate::objective::OmniObjectiveConfig;
    use crate::test_util::tiny_disc_cfg;
    use folo_data::world::FrameBox;
    use folo_nn::Module;
    use folo_vision::model::HeadMode;

    #[test]
    fn bptt_self_forcing_boundary_and_o2o_eval_perception_reuse() {
        let mcfg = tiny_disc_cfg(2).with_o2o_head(true).with_object_prior(true).with_reward_done(false);
        let model = FoloOmniModel::new(mcfg, &mut Rng::seed(731)).unwrap();
        {
            let _ng = no_grad();
            let mut prng = Rng::seed(732);
            for (n, p) in model.named_parameters() {
                if n.contains("detect_head.o2o.") {
                    p.copy_from(&Tensor::randn(p.dims(), 0.0, 1.5, &mut prng)).unwrap();
                }
            }
        }

        let prev_ctx =
            Tensor::cat(&[Tensor::full([2, 3, 32, 32], 0.1), Tensor::full([2, 3, 32, 32], 0.75)], 1).unwrap();
        let gt_ctx =
            Tensor::cat(&[Tensor::full([2, 3, 32, 32], -0.5), Tensor::full([2, 3, 32, 32], -0.25)], 1)
                .unwrap();
        let act = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
        let (out, _, _) = apply_bptt_self_forcing(
            &model,
            &gt_ctx,
            &prev_ctx,
            &act,
            None,
            None,
            None,
            &[0],
            &[1],
            false,
            0.0,
            &mut Rng::seed(9),
        )
        .unwrap();
        for (bi, ch, want) in [(0, 0, 0.75f32), (1, 0, -0.5), (1, 3, -0.25)] {
            assert!(
                out.narrow(0, bi, 1)
                    .unwrap()
                    .narrow(1, ch, 3)
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap()
                    .iter()
                    .all(|&v| (v - want).abs() < 1e-6)
            );
        }

        let mut drng = Rng::seed(733);
        let (x1, ctx) = (
            Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut drng),
            Tensor::randn([2, 6, 32, 32], 0.0, 0.5, &mut drng),
        );
        let boxes = vec![
            vec![FrameBox { class_id: 0, cx: 0.5, cy: 0.5, w: 0.25, h: 0.25 }],
            vec![FrameBox { class_id: 1, cx: 0.4, cy: 0.6, w: 0.25, h: 0.25 }],
        ];
        let obj = OmniObjective::new(OmniObjectiveConfig {
            context_noise_prob: 0.0,
            cfg_drop_prob: 0.0,
            det_loss_weight: 1.0,
            future_feat_weight: 0.0,
            future_det_weight: 0.0,
            temporal_det_weight: 0.0,
            ..OmniObjectiveConfig::default()
        })
        .unwrap();
        let bits = |t: &Tensor| t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let step_reuse = || {
            obj.compute_joint_step_tensors_with_reuse(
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
                None,
                1.0,
                None,
                true,
                &mut Rng::seed(734),
            )
            .unwrap()
            .2
            .unwrap()
        };

        model.eval();
        assert_eq!(model.detect_head.head_mode(), HeadMode::O2o);
        let reuse_ev = step_reuse();
        assert!(reuse_ev.ctx.is_none());
        assert_eq!(
            bits(&reuse_ev.live_n3),
            bits(&model.encode_frame_n3(&ctx.narrow(1, 3, 3).unwrap()).unwrap())
        );
        let ref_o2m = model.extract_perception_context(&ctx).unwrap();
        assert_eq!(
            bits(
                &resolve_bptt_sf_perception(&model, &ctx, Some(&reuse_ev), None, &[0, 1], 2, Device::Cpu)
                    .unwrap()
                    .s3
            ),
            bits(&ref_o2m.s3)
        );

        model.train();
        let reuse_tr = step_reuse();
        assert!(reuse_tr.ctx.is_some());
        assert_eq!(
            bits(
                &resolve_bptt_sf_perception(&model, &ctx, Some(&reuse_tr), None, &[0, 1], 2, Device::Cpu)
                    .unwrap()
                    .s3
            ),
            bits(&ref_o2m.s3)
        );
    }

    #[test]
    fn bptt_self_forcing_carries_dropped_actions_and_resets_at_boundary() {
        let mcfg = tiny_disc_cfg(2).with_object_prior(false).with_reward_done(false);
        let null_id = 4u32; // tiny_disc_cfg has num_actions = 4
        let model = FoloOmniModel::new(mcfg.clone(), &mut Rng::seed(741)).unwrap();

        let prev_ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.3, &mut Rng::seed(742));
        let gt_ctx_1 = Tensor::randn([2, 6, 32, 32], 0.0, 0.3, &mut Rng::seed(743));
        let gt_ctx_2 = Tensor::randn([2, 6, 32, 32], 0.0, 0.3, &mut Rng::seed(744));

        // Step 0 -> 1: lane 0 selected with drop_prob=1.0, lane 1 crosses episode boundary.
        let act_0 = Tensor::from_vec(vec![0u32, 1, 2, 3], [2, 2]).unwrap();
        let gt_act_1 = Tensor::from_vec(vec![1u32, 2, 0, 1], [2, 2]).unwrap();
        let (ctx_1, _, used_1) = apply_bptt_self_forcing(
            &model,
            &gt_ctx_1,
            &prev_ctx,
            &act_0,
            None,
            None,
            None,
            &[0],
            &[1],
            false,
            1.0,
            &mut Rng::seed(745),
        )
        .unwrap();
        // `used_1` dropped slot L-1 to null on lane 0, kept lane 1's GT action.
        assert_eq!(used_1.to_vec::<u32>().unwrap(), vec![0, null_id, 2, 3]);
        let carried_1 = super::super::advance_carried_action_window(
            &used_1,
            &gt_act_1,
            &[1],
            &mcfg.action,
            2,
            2,
            Device::Cpu,
        )
        .unwrap();
        // Lane 0 carries `[null_id, 2]` (shifted from `used_1` + new current GT action 2);
        // Lane 1 resets to `[0, 1]` from `gt_act_1` because of boundary.
        assert_eq!(carried_1.to_vec::<u32>().unwrap(), vec![null_id, 2, 0, 1]);

        // Step 1 -> 2: second consecutive drop on lane 0 produces `[null_id, null_id]` as the
        // action tensor fed into self-forcing!
        let (_, _, used_2) = apply_bptt_self_forcing(
            &model,
            &gt_ctx_2,
            &ctx_1,
            &carried_1,
            None,
            None,
            None,
            &[0],
            &[],
            false,
            1.0,
            &mut Rng::seed(746),
        )
        .unwrap();
        assert_eq!(used_2.to_vec::<u32>().unwrap(), vec![null_id, null_id, 0, 1]);
    }
}
