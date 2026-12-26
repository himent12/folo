//! Truncated BPTT microbatch unrolling and perception-reusing BPTT Self-Forcing for
//! [`super::super::OmniTrainer`].

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_data::world::SequenceBatch;
use folo_world::apply_context_noise;

use super::occlusion::SustainedOcclusionState;
use super::{
    PrevN3Cache, UnpackedOmniStep, extract_step_boxes, integrate_self_forcing_euler, interior_ep_start_slots,
    merge_rows_at_lanes, pack_action_window, pack_frame_pair, pack_reward_done, u32_idx_on,
};
use crate::config::OmniModelConfig;
use crate::error::{Result, ensure_omni};
use crate::model::ops::match_dtype;
use crate::model::{FoloOmniModel, OmniPerceptionContext};
use crate::objective::{
    JointStepOptions, OmniLossTensors, OmniObjective, SpanOcclusionOverride, StepPerceptionReuse,
    apply_current_action_dropout,
};
use crate::train::teacher::{FrozenVisionTeacher, SlotLabels};

/// Per-microbatch options for [`compute_omni_bptt_microbatch`].
pub(in crate::train) struct OmniBpttOptions<'a> {
    pub cfg: &'a crate::train::OmniTrainConfig,
    pub has_rewards: bool,
    pub has_dones: bool,
    pub use_boxes: bool,
    pub self_forcing_prob: f32,
    pub o2m_w: f32,
    pub det_loss_scale: f32,
}

/// Unpack a single step `step_offset` (`0..bptt_steps`) from `batch` with interior-boundary isolation.
fn unpack_bptt_step(
    batch: &SequenceBatch,
    frames: &[f32],
    step_offset: usize,
    cfg: &OmniModelConfig,
    opts: &OmniBpttOptions<'_>,
) -> Result<UnpackedOmniStep> {
    let device = opts.cfg.device;
    let [b, t, c, _, _] = batch.shape;
    let l = cfg.context_len;
    let c_z = cfg.latent_channels;
    ensure_omni!(
        c == c_z && t > l + step_offset,
        "SequenceBatch shape {:?} incompatible with latent_channels={c_z}, context_len={l}, step_offset={step_offset}",
        batch.shape
    );
    ensure_omni!(!frames.is_empty(), "OmniTrainer requires float frames (`u8_frames = false`)");

    let steps = t - 1;
    let act_step = step_offset + l - 1;
    let ep_starts = interior_ep_start_slots(batch, b, l, steps, step_offset);

    // Keep validation and packing on the host until both frame and action targets are ready.
    let (mut ctx, mut x1) = pack_frame_pair(
        frames,
        batch.shape,
        l,
        step_offset,
        &ep_starts,
        Device::Cpu,
        Vec::extend_from_slice,
    )?;
    let mut act = pack_action_window(batch, &cfg.action, b, l, steps, step_offset, &ep_starts, true)?;
    let (cur_boxes, next_boxes) = extract_step_boxes(batch, b, l, step_offset, opts.use_boxes)?;

    let (mut rew, mut done) =
        pack_reward_done(batch, cfg, act_step, opts.has_rewards, opts.has_dones, Device::Cpu)?;

    if !device.is_cpu() {
        ctx = ctx.to_device(device)?;
        x1 = x1.to_device(device)?;
        act = act.to_device(device)?;
        rew = rew.map(|t| t.to_device(device)).transpose()?;
        done = done.map(|t| t.to_device(device)).transpose()?;
    }

    Ok(UnpackedOmniStep {
        x1,
        ctx,
        act,
        rew,
        done,
        current: SlotLabels::ground_truth(cur_boxes),
        next: SlotLabels::ground_truth(next_boxes),
    })
}

struct PrevBpttStep {
    ctx: Tensor,
    act: Tensor,
    h_in: Option<Tensor>,
    perception_reuse: Option<StepPerceptionReuse>,
}

/// Unroll `opts.cfg.bptt_steps` consecutive steps over `batch`, threading `SpatialMemoryCell`'s
/// recurrent state through autograd, applying optional per-lane BPTT Self-Forcing (reusing
/// detached clean `OmniPerceptionContext` / `prev_n3` and skipping `OmniRewardDoneHead`) and
/// Diffusion Forcing, and averaging losses on device with a differentiable total
/// with ZERO mid-step GPU→CPU syncs.
#[allow(clippy::too_many_arguments)]
pub(in crate::train) fn compute_omni_bptt_microbatch(
    objective: &OmniObjective,
    model: &FoloOmniModel,
    teacher: Option<&FoloOmniModel>,
    vision_teacher: Option<&FrozenVisionTeacher>,
    batch: &SequenceBatch,
    frames: &[f32],
    opts: OmniBpttOptions<'_>,
    rng: &mut Rng,
) -> Result<(OmniLossTensors, u64, u64)> {
    let bptt_steps = opts.cfg.bptt_steps;
    let device = opts.cfg.device;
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

    let mut sums: Option<OmniLossTensors> = None;
    let mut pseudo_boxes_generated = 0u64;
    let mut self_forcing_replacements = 0u64;
    let mut carried_labels = None;

    for k in 0..bptt_steps {
        let mut step_data = unpack_bptt_step(batch, frames, k, mcfg, &opts)?;
        if let Some(vt) = vision_teacher {
            let count = vt.resolve_step_boxes(&mut step_data, mcfg, carried_labels.take())?;
            pseudo_boxes_generated = pseudo_boxes_generated.saturating_add(count);
        }

        let mut step_prev_n3_holder: Option<(Tensor, Vec<bool>)> = None;
        if k > 0 {
            let prev_act_step = (k - 1) + mcfg.context_len - 1;
            let boundary_lanes = if let Some(prev) = prev_step.take() {
                let (selected_lanes, bnd_lanes) =
                    select_bptt_sf_and_boundary_lanes(batch, prev_act_step, opts.self_forcing_prob, rng);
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
                        opts.cfg.self_forcing_action_drop_prob,
                        opts.cfg.self_forcing_ode_steps,
                        opts.cfg.amp,
                        rng,
                    )?;
                    step_data.ctx = next_ctx;
                    if opts.cfg.self_forcing_action_drop_prob > 0.0 && mcfg.context_len >= 2 {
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
                collect_bptt_boundary_lanes(batch, prev_act_step)
            };
            if let Some(ref mut occ) = occ_state
                && !boundary_lanes.is_empty()
            {
                occ.on_boundaries(&boundary_lanes);
            }

            if let Some(prev_r) = prev_live_reuse.take()
                && opts.cfg.context_noise_std == 0.0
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
        let ctx_in = if opts.cfg.context_noise_std > 0.0 {
            apply_context_noise(
                &step_data.ctx,
                mcfg.context_len,
                mcfg.latent_channels,
                opts.cfg.context_noise_std,
                mcfg.latent_space,
                rng,
            )?
        } else {
            step_data.ctx.clone()
        };

        let want_reuse = k + 1 < bptt_steps && opts.cfg.context_noise_std == 0.0 && mcfg.object_prior;
        let prev_n3_arg = step_prev_n3_holder.as_ref().map(|(t, m)| (t, m.as_slice()));
        let span_x1_holder = occ_state.as_ref().map(|occ| (occ.step_x1_rects(k).0, occ.pixel_fill()));
        let span_override = span_x1_holder.as_ref().map(|(rects, fill)| SpanOcclusionOverride {
            x1_rects: rects.as_slice(),
            pixel_fill: *fill,
            causal_memory_carry: k + 1 < bptt_steps && mcfg.memory_channels > 0,
            cur_det_valid_lanes: cur_det_valid_holder.as_deref(),
        });
        let (lt, h_next, step_reuse) = objective.compute_joint_step_tensors(
            model,
            teacher,
            &step_data.x1,
            &ctx_in,
            &step_data.act,
            step_data.rew.as_ref(),
            step_data.done.as_ref(),
            step_data.current.boxes.as_deref(),
            step_data.next.boxes.as_deref(),
            h.as_ref(),
            JointStepOptions {
                o2m_w: opts.o2m_w,
                det_loss_scale: opts.det_loss_scale,
                cur_is_pseudo: step_data.current.pseudo.as_deref(),
                next_is_pseudo: step_data.next.pseudo.as_deref(),
                pseudo_label_weight: vision_teacher.map_or(1.0, |vt| vt.config().pseudo_label_weight),
                prev_n3_reuse: prev_n3_arg,
                want_perception_reuse: want_reuse,
                span_override: span_override.as_ref(),
            },
            rng,
        )?;

        let cue_ctx_for_gap = (k == 0 && occ_state.is_some()).then(|| step_data.ctx.clone());
        if k + 1 < bptt_steps {
            // Once the loss has borrowed the target, move its labels to the next step.
            if vision_teacher.is_some() {
                carried_labels = Some(step_data.next);
            }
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
                        let bnd = collect_bptt_boundary_lanes(batch, act_step);
                        h_masked = occ.apply_detached_gap_carry(model, cue_ctx, h_masked, &bnd, device)?;
                    }
                    Some(h_masked)
                }
                None => None,
            }
        } else {
            h_next
        };

        with_autocast(false, || OmniLossTensors::accumulate(&mut sums, lt))?;
    }
    let packed = sums.expect("bptt_steps >= 1").average(bptt_steps)?;
    Ok((packed, pseudo_boxes_generated, self_forcing_replacements))
}

fn boundary_flags(batch: &SequenceBatch, act_step: usize) -> impl Iterator<Item = bool> + '_ {
    let [b, t, ..] = batch.shape;
    let steps = t - 1;
    let has_mask = batch.step_mask.len() >= b * steps;
    let has_dones = batch.dones.len() >= b * steps;
    (0..b).map(move |bi| {
        let idx = bi * steps + act_step;
        (has_mask && batch.step_mask[idx] == 0) || (has_dones && batch.dones[idx] != 0)
    })
}

fn collect_bptt_boundary_lanes(batch: &SequenceBatch, act_step: usize) -> Vec<u32> {
    boundary_flags(batch, act_step).enumerate().filter_map(|(bi, reset)| reset.then_some(bi as u32)).collect()
}

fn select_bptt_sf_and_boundary_lanes(
    batch: &SequenceBatch,
    prev_act_step: usize,
    self_forcing_prob: f32,
    rng: &mut Rng,
) -> (Vec<u32>, Vec<u32>) {
    let mut selected = Vec::new();
    let mut boundaries = Vec::new();
    for (bi, reset) in boundary_flags(batch, prev_act_step).enumerate() {
        if reset {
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
    ode_steps: usize,
    amp: bool,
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
        let x_self = integrate_self_forcing_euler(
            model,
            &z0,
            &in_ctx,
            &in_act,
            in_h.as_ref(),
            pctx.as_ref(),
            ode_steps,
            cfg.latent_space,
            amp,
        )?;
        let next_cache = if want_next_n3 && l >= 2 {
            pctx.map(|c| PrevN3Cache::from_selected(c.n3, selected_lanes, boundary_lanes, b))
        } else {
            None
        };

        let frame = with_autocast(false, || -> Result<Tensor> {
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
    if batch.dones.len() < b * steps && batch.step_mask.len() < b * steps {
        return Ok(h_cur);
    }
    let mut any_reset = false;
    let mut keep = Vec::with_capacity(b);
    for reset in boundary_flags(batch, act_step) {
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
            1,
            false,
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
            obj.compute_joint_step_tensors(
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
                crate::objective::JointStepOptions { want_perception_reuse: true, ..Default::default() },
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
            1,
            false,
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
            1,
            false,
            &mut Rng::seed(746),
        )
        .unwrap();
        assert_eq!(used_2.to_vec::<u32>().unwrap(), vec![null_id, null_id, 0, 1]);
    }
}
