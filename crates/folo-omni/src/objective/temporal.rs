//! Perception extraction, subset context-corruption perception reuse, fused causal temporal prior
//! + high-`t` decoding, and clean-row JEPA target-neck reuse for [`super::OmniObjective`].

use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
use folo_vision::model::v2::HeadOutputV2;

use super::loss_helpers::{match_dtype, to_device_f32};
use crate::error::Result;
use crate::model::{
    FoloOmniModel, FuturePyramid, OmniNeckFeatures, OmniPerceptionContext, OmniVelocityOpts,
    PerceptionPyramid,
};

/// Detach every tensor in an [`OmniPerceptionContext`] for `no_grad` causal prior reuse.
pub(super) fn detach_perception_ctx(ctx: &OmniPerceptionContext) -> OmniPerceptionContext {
    OmniPerceptionContext {
        n3: ctx.n3.detach(),
        n4: ctx.n4.detach(),
        n5: ctx.n5.detach(),
        s3: ctx.s3.detach(),
        s4: ctx.s4.detach(),
        s5: ctx.s5.detach(),
        delta_n3: ctx.delta_n3.detach(),
        scene_vec: ctx.scene_vec.detach(),
    }
}

/// Gather batch rows `idx` while keeping native `F16` on GPU (where `index_select_backward`
/// accumulates in `F32` and returns `F16` natively) and only promoting differentiable CPU `F16`
/// tensors to `F32` because `CpuBackend::index_select_backward` is `F32`-only.
pub(super) fn index_select_batch_amp_safe(t: &Tensor, idx: &Tensor) -> Result<Tensor> {
    if t.device().is_cpu() && t.dtype() == DType::F16 && t.requires_grad() && folo_core::is_grad_enabled() {
        Ok(t.to_dtype(DType::F32)?.index_select(0, idx)?)
    } else {
        Ok(t.index_select(0, idx)?)
    }
}

/// Select a subset of batch rows from an [`OmniPerceptionContext`] on the live autograd tape
/// (zero-copy when all rows selected).
fn select_perception_ctx(
    ctx: &OmniPerceptionContext,
    idx: &Tensor,
    selected_len: usize,
    batch: usize,
) -> Result<OmniPerceptionContext> {
    if selected_len == batch {
        return Ok(ctx.clone());
    }
    Ok(OmniPerceptionContext {
        n3: index_select_batch_amp_safe(&ctx.n3, idx)?,
        n4: index_select_batch_amp_safe(&ctx.n4, idx)?,
        n5: index_select_batch_amp_safe(&ctx.n5, idx)?,
        s3: index_select_batch_amp_safe(&ctx.s3, idx)?,
        s4: index_select_batch_amp_safe(&ctx.s4, idx)?,
        s5: index_select_batch_amp_safe(&ctx.s5, idx)?,
        delta_n3: index_select_batch_amp_safe(&ctx.delta_n3, idx)?,
        scene_vec: index_select_batch_amp_safe(&ctx.scene_vec, idx)?,
    })
}

/// Select a subset of batch rows from a detached [`OmniPerceptionContext`] inside `no_grad()`,
/// keeping native `F16`/`F32` dtype without forcing unnecessary `F16 -> F32` casts.
fn select_perception_ctx_no_grad(
    ctx: &OmniPerceptionContext,
    idx: &Tensor,
    selected_len: usize,
    batch: usize,
) -> Result<OmniPerceptionContext> {
    if selected_len == batch {
        return Ok(detach_perception_ctx(ctx));
    }
    Ok(OmniPerceptionContext {
        n3: ctx.n3.detach().index_select(0, idx)?,
        n4: ctx.n4.detach().index_select(0, idx)?,
        n5: ctx.n5.detach().index_select(0, idx)?,
        s3: ctx.s3.detach().index_select(0, idx)?,
        s4: ctx.s4.detach().index_select(0, idx)?,
        s5: ctx.s5.detach().index_select(0, idx)?,
        delta_n3: ctx.delta_n3.detach().index_select(0, idx)?,
        scene_vec: ctx.scene_vec.detach().index_select(0, idx)?,
    })
}

/// Merge a small corrupted-lane [`OmniPerceptionContext`] (`K` rows) into a full-batch detached
/// clean [`OmniPerceptionContext`] (`B` rows) inside `no_grad()`, keeping native `F16`/`F32` dtypes.
fn merge_perception_ctx_no_grad(
    clean_full: &OmniPerceptionContext,
    corrupt_sub: &OmniPerceptionContext,
    corrupt_lanes: &[u32],
    batch: usize,
    device: Device,
) -> Result<OmniPerceptionContext> {
    let mut merge: Vec<u32> = (0..batch as u32).collect();
    for (pos, &lane) in corrupt_lanes.iter().enumerate() {
        merge[lane as usize] = (batch + pos) as u32;
    }
    let m_cpu = Tensor::from_slice(&merge, [batch])?;
    let m_idx = if device.is_cpu() { m_cpu } else { m_cpu.to_device(device)? };
    let join = |clean: &Tensor, corr: &Tensor| -> Result<Tensor> {
        let c0 = clean.detach();
        let c1 = match_dtype(&corr.detach(), c0.dtype())?;
        Ok(Tensor::cat(&[c0, c1], 0)?.index_select(0, &m_idx)?)
    };
    Ok(OmniPerceptionContext {
        n3: join(&clean_full.n3, &corrupt_sub.n3)?,
        n4: join(&clean_full.n4, &corrupt_sub.n4)?,
        n5: join(&clean_full.n5, &corrupt_sub.n5)?,
        s3: join(&clean_full.s3, &corrupt_sub.s3)?,
        s4: join(&clean_full.s4, &corrupt_sub.s4)?,
        s5: join(&clean_full.s5, &corrupt_sub.s5)?,
        delta_n3: join(&clean_full.delta_n3, &corrupt_sub.delta_n3)?,
        scene_vec: join(&clean_full.scene_vec, &corrupt_sub.scene_vec)?,
    })
}

/// Extract [`OmniPerceptionContext`], optional current-frame [`HeadOutputV2`], and optional
/// detached `n3_prev` (`[B, neck_c3, H/8, W/8]` when `context_len >= 2` and requested) in a single
/// batched pass through `OmniPerceptionEncoder::forward_neck_inputs_opt` + `OmniNeck` +
/// `OmniDetectHead`.
///
/// Drops full-resolution `s0` and half-resolution `s1` immediately after `down1`/`down2` (reducing
/// peak GPU buffer residency) and skips unused `scene_vec` (`GAP+GMP+cat`) whenever
/// `model.config().object_prior == false`.
pub(super) fn extract_perception_and_optional_head(
    model: &FoloOmniModel,
    context: &Tensor,
    need_det_head: bool,
    need_prev_n3_det: bool,
    pixel_hw: [usize; 2],
    prev_n3_reuse: Option<(&Tensor, &[bool])>,
) -> Result<(OmniPerceptionContext, Option<HeadOutputV2>, Option<Tensor>)> {
    let cfg = model.config();
    let c_z = cfg.latent_channels;
    let l = cfg.context_len;
    let need_scene_vec = cfg.object_prior;
    let (b, _, _, _) = context.dims4()?;
    let ctx_cast = match_dtype(context, model.weight_dtype())?;

    let (neck_last, delta_n3, scene_vec, prev_n3_det) = if l >= 2 {
        let c_last = ctx_cast.narrow(1, c_z * (l - 1), c_z)?;
        let reuse_plan = prev_n3_reuse.and_then(|(prev_n3, mask)| {
            (mask.len() == b).then(|| {
                let dirty: Vec<u32> =
                    mask.iter().enumerate().filter_map(|(bi, &ok)| (!ok).then_some(bi as u32)).collect();
                (prev_n3, dirty)
            })
        });
        match reuse_plan {
            Some((prev_n3, dirty_idx)) if dirty_idx.is_empty() => {
                let pyr_last = model.encoder.forward_neck_inputs_opt(&c_last, need_scene_vec)?;
                let neck_last = model.neck.forward_from_inputs(&pyr_last)?;
                let scene_vec = pyr_last.scene_vec;
                drop((pyr_last.s2, pyr_last.p3, pyr_last.p4, pyr_last.p5));
                let prev_c = match_dtype(prev_n3, neck_last.n3.dtype())?;
                let delta_n3 = neck_last.n3.sub(&prev_c)?;
                let p_det = need_prev_n3_det.then(|| prev_c.detach());
                (neck_last, delta_n3, scene_vec, p_det)
            }
            Some((prev_n3, dirty_idx)) if dirty_idx.len() < b => {
                let dev = context.device();
                let k_dirty = dirty_idx.len();
                let d_cpu = Tensor::from_slice(&dirty_idx, [k_dirty])?;
                let d_idx = if dev.is_cpu() { d_cpu } else { d_cpu.to_device(dev)? };
                let c_prev = ctx_cast.narrow(1, c_z * (l - 2), c_z)?;
                let c_prev_dirty =
                    match_dtype(&index_select_batch_amp_safe(&c_prev, &d_idx)?, c_last.dtype())?;
                let stacked = Tensor::cat(&[c_prev_dirty, c_last], 0)?;
                let pyr_s = model.encoder.forward_neck_inputs_opt(&stacked, need_scene_vec)?;
                // `forward_pair_offset_last_with_prev_n3` consumes only `(s2, p3, p4, p5)`; wrap
                // `NeckInputs` with lightweight ref-counted `p5` placeholders so `s0`/`s1` are
                // never retained.
                let neck_view = PerceptionPyramid {
                    s0: pyr_s.p5.clone(),
                    s1: pyr_s.p5.clone(),
                    s2: pyr_s.s2,
                    p3: pyr_s.p3,
                    p4: pyr_s.p4,
                    p5: pyr_s.p5,
                    scene_vec: pyr_s.scene_vec.narrow(0, k_dirty, b)?,
                };
                let (neck_last, n3_dirty) =
                    model.neck.forward_pair_offset_last_with_prev_n3(&neck_view, k_dirty, b)?;
                let scene_vec = neck_view.scene_vec;
                drop((neck_view.s0, neck_view.s1, neck_view.s2, neck_view.p3, neck_view.p4, neck_view.p5));

                let mut merge: Vec<u32> = (0..b as u32).collect();
                for (pos, &lane) in dirty_idx.iter().enumerate() {
                    merge[lane as usize] = (b + pos) as u32;
                }
                let m_cpu = Tensor::from_slice(&merge, [b])?;
                let m_idx = if dev.is_cpu() { m_cpu } else { m_cpu.to_device(dev)? };
                let merged_n3_prev = if dev.is_cpu()
                    && (prev_n3.dtype() == DType::F16 || n3_dirty.dtype() == DType::F16)
                    && (prev_n3.requires_grad() || n3_dirty.requires_grad())
                    && folo_core::is_grad_enabled()
                {
                    let a = match_dtype(prev_n3, DType::F32)?;
                    let c = match_dtype(&n3_dirty, DType::F32)?;
                    let m = Tensor::cat(&[a, c], 0)?.index_select(0, &m_idx)?;
                    match_dtype(&m, neck_last.n3.dtype())?
                } else {
                    let c = match_dtype(&n3_dirty, prev_n3.dtype())?;
                    let m = Tensor::cat(&[prev_n3.clone(), c], 0)?.index_select(0, &m_idx)?;
                    match_dtype(&m, neck_last.n3.dtype())?
                };
                let delta_n3 = neck_last.n3.sub(&merged_n3_prev)?;
                let p_det = need_prev_n3_det.then(|| merged_n3_prev.detach());
                (neck_last, delta_n3, scene_vec, p_det)
            }
            _ => {
                let c_prev = ctx_cast.narrow(1, c_z * (l - 2), c_z)?;
                let pair = Tensor::cat(&[c_prev, c_last], 0)?;
                let pyr_pair = model.encoder.forward_neck_inputs_opt(&pair, need_scene_vec)?;
                // `forward_pair_last_with_prev_n3` consumes only `(s2, p3, p4, p5)`; wrap
                // `NeckInputs` with lightweight ref-counted `p5` placeholders so `s0`/`s1` are
                // never retained while keeping `forward_pair_last_with_prev_n3` exercised.
                let neck_view = PerceptionPyramid {
                    s0: pyr_pair.p5.clone(),
                    s1: pyr_pair.p5.clone(),
                    s2: pyr_pair.s2,
                    p3: pyr_pair.p3,
                    p4: pyr_pair.p4,
                    p5: pyr_pair.p5,
                    scene_vec: pyr_pair.scene_vec.narrow(0, b, b)?,
                };
                let (neck_last, n3_prev) = model.neck.forward_pair_last_with_prev_n3(&neck_view, b)?;
                let scene_vec = neck_view.scene_vec;
                drop((neck_view.s0, neck_view.s1, neck_view.s2, neck_view.p3, neck_view.p4, neck_view.p5));
                let delta_n3 = neck_last.n3.sub(&n3_prev)?;
                let p_det = need_prev_n3_det.then(|| n3_prev.detach());
                (neck_last, delta_n3, scene_vec, p_det)
            }
        }
    } else {
        let pyr = model.encoder.forward_neck_inputs_opt(&ctx_cast, need_scene_vec)?;
        let neck = model.neck.forward_from_inputs(&pyr)?;
        let scene_vec = pyr.scene_vec;
        drop((pyr.s2, pyr.p3, pyr.p4, pyr.p5));
        let delta_n3 = Tensor::zeros_with(neck.n3.dims(), neck.n3.dtype(), neck.n3.device())?;
        (neck, delta_n3, scene_vec, None)
    };

    let (head_opt, [cls3, cls4, cls5]) = if need_det_head {
        let (head, cls_maps) = model.detect_head.forward_with_cls_maps(&neck_last, pixel_hw)?;
        (Some(head), cls_maps)
    } else {
        let cls_maps = model.detect_head.forward_cls_maps_only(&neck_last)?;
        (None, cls_maps)
    };

    let s3 = cls3.sigmoid()?;
    let s4 = cls4.sigmoid()?;
    let s5 = cls5.sigmoid()?;
    let ctx = OmniPerceptionContext {
        n3: neck_last.n3,
        n4: neck_last.n4,
        n5: neck_last.n5,
        s3,
        s4,
        s5,
        delta_n3,
        scene_vec,
    };
    Ok((ctx, head_opt, prev_n3_det))
}

/// Build the strictly causal `no_grad` `t = 0, z0 = 0` temporal [`FuturePyramid`] AND (whenever
/// `emit_future && !high_t_idx.is_empty()`) fuse causal high-`t` velocity decoding:
///
/// - **Subset-only context-corruption perception**: when `ctx_corrupted` is true, runs
///   `extract_perception_context_with_prev_n3` ONLY on the `K_ctx` corrupted lanes (reusing
///   detached `prev_n3_det` so `c_prev` is never re-encoded) and merges with detached clean
///   `perception_ctx` on the remaining `B - K_ctx` lanes.
/// - **Clean/corrupt `high_t` split**: runs the fused `predict_future_pyramid_and_subset_velocity`
///   pass for all `clean_high_t` lanes (`!ctx_sel[i]`) inside the temporal pass with zero extra
///   dynamics work, and ONLY decodes the tiny `corrupt_high_t` subset cleanly from `ctx_noisy`.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_temporal_prior_and_high_t_causal(
    model: &FoloOmniModel,
    ctx_noisy: &Tensor,
    ctx_for_temporal: &Tensor,
    ctx_sel: Option<&[bool]>,
    ctx_corrupted: bool,
    perception_ctx: Option<&OmniPerceptionContext>,
    prev_n3_det: Option<&Tensor>,
    tau_dev: &Tensor,
    action_in: &Tensor,
    memory: Option<&Tensor>,
    emit_future: bool,
    high_t_idx: &[u32],
    batch: usize,
    channels: usize,
    h: usize,
    w: usize,
    device: Device,
) -> Result<(FuturePyramid, Option<Tensor>)> {
    let mcfg = model.config();
    let _ng = no_grad();
    let z0_det = Tensor::zeros_with([batch, channels, h, w], DType::F32, device)?;
    let t_zero = Tensor::zeros_with([batch], DType::F32, device)?;
    let mem_det = memory.map(Tensor::detach);

    // 1. Resolve detached perception context for `ctx_for_temporal` (corrupted subset only!).
    let pctx_det = if !mcfg.object_prior {
        None
    } else if ctx_corrupted {
        let sel_mask = ctx_sel.expect("ctx_corrupted implies ctx_sel");
        let corr_lanes: Vec<u32> =
            sel_mask.iter().enumerate().filter_map(|(bi, &s)| s.then_some(bi as u32)).collect();
        let k_ctx = corr_lanes.len();
        if k_ctx == batch {
            Some(model.extract_perception_context_with_prev_n3(ctx_for_temporal, prev_n3_det)?)
        } else {
            let idx_cpu = Tensor::from_slice(&corr_lanes, [k_ctx])?;
            let idx_dev = if device.is_cpu() { idx_cpu } else { idx_cpu.to_device(device)? };
            let ctx_sub = ctx_for_temporal.index_select(0, &idx_dev)?;
            let prev_n3_sub = prev_n3_det.map(|p| p.index_select(0, &idx_dev)).transpose()?;
            let corr_pctx = model.extract_perception_context_with_prev_n3(&ctx_sub, prev_n3_sub.as_ref())?;
            let clean_full = perception_ctx.expect("perception_ctx extracted when object_prior");
            Some(merge_perception_ctx_no_grad(clean_full, &corr_pctx, &corr_lanes, batch, device)?)
        }
    } else {
        perception_ctx.map(detach_perception_ctx)
    };

    // 2. Partition `high_t_idx` into clean vs context-corrupted lanes for zero-waste decoding.
    if !emit_future || high_t_idx.is_empty() {
        let fp = model.predict_future_pyramid_only(
            &z0_det,
            ctx_for_temporal,
            &t_zero,
            tau_dev,
            action_in,
            mem_det.as_ref(),
            pctx_det.as_ref(),
        )?;
        return Ok((FuturePyramid { f3: fp.f3.detach(), f4: fp.f4.detach(), f5: fp.f5.detach() }, None));
    }

    let (clean_high_t, corrupt_high_t): (Vec<u32>, Vec<u32>) = if ctx_corrupted {
        let sel_mask = ctx_sel.expect("ctx_corrupted implies ctx_sel");
        high_t_idx.iter().copied().partition(|&lane| !sel_mask[lane as usize])
    } else {
        (high_t_idx.to_vec(), Vec::new())
    };

    if clean_high_t.is_empty() {
        // Every high-t lane was context-corrupted: skip decoding inside the temporal pass and let
        // `compute_causal_high_t_future_pyramid` decode cleanly from `ctx_noisy`.
        let fp = model.predict_future_pyramid_only(
            &z0_det,
            ctx_for_temporal,
            &t_zero,
            tau_dev,
            action_in,
            mem_det.as_ref(),
            pctx_det.as_ref(),
        )?;
        return Ok((FuturePyramid { f3: fp.f3.detach(), f4: fp.f4.detach(), f5: fp.f5.detach() }, None));
    }

    let (fp, vel_clean_hi) = model.predict_future_pyramid_and_subset_velocity(
        &z0_det,
        ctx_for_temporal,
        &t_zero,
        tau_dev,
        action_in,
        mem_det.as_ref(),
        pctx_det.as_ref(),
        &clean_high_t,
    )?;
    let x1_hat_clean = with_autocast(false, || -> Result<Tensor> {
        let v = match_dtype(&vel_clean_hi, DType::F32)?;
        Ok(if mcfg.latent_space { v } else { v.clamp(-1.0, 1.0)? }.detach())
    })?;

    let causal_x1_hat_hi = if corrupt_high_t.is_empty() {
        x1_hat_clean
    } else {
        // Decode ONLY the tiny `corrupt_high_t` subset cleanly from `ctx_noisy` + clean `perception_ctx`.
        let k_ch = corrupt_high_t.len();
        let ch_cpu = Tensor::from_slice(&corrupt_high_t, [k_ch])?;
        let ch_idx = if device.is_cpu() { ch_cpu } else { ch_cpu.to_device(device)? };
        let z0_ch = Tensor::zeros_with([k_ch, channels, h, w], DType::F32, device)?;
        let t_zero_ch = Tensor::zeros_with([k_ch], DType::F32, device)?;
        let ctx_ch = ctx_noisy.index_select(0, &ch_idx)?;
        let tau_ch = tau_dev.index_select(0, &ch_idx)?;
        let act_ch = action_in.index_select(0, &ch_idx)?;
        let mem_ch = mem_det.as_ref().map(|m| m.index_select(0, &ch_idx)).transpose()?;
        let pctx_ch = if mcfg.object_prior {
            perception_ctx.map(|p| select_perception_ctx_no_grad(p, &ch_idx, k_ch, batch)).transpose()?
        } else {
            None
        };
        let vel_corr = model
            .predict_velocity_omni_opts(
                &z0_ch,
                &ctx_ch,
                &t_zero_ch,
                &tau_ch,
                &act_ch,
                mem_ch.as_ref(),
                pctx_ch.as_ref(),
                OmniVelocityOpts { emit_future: false, compute_reward_done: false },
            )?
            .velocity;
        let x1_hat_corr = with_autocast(false, || -> Result<Tensor> {
            let v = match_dtype(&vel_corr, DType::F32)?;
            Ok(if mcfg.latent_space { v } else { v.clamp(-1.0, 1.0)? }.detach())
        })?;

        let sel_mask = ctx_sel.expect("ctx_corrupted implies ctx_sel");
        let n_clean = clean_high_t.len() as u32;
        let mut order = Vec::with_capacity(high_t_idx.len());
        let mut ci = 0u32;
        let mut di = 0u32;
        for &lane in high_t_idx {
            if !sel_mask[lane as usize] {
                order.push(ci);
                ci += 1;
            } else {
                order.push(n_clean + di);
                di += 1;
            }
        }
        let ord_cpu = Tensor::from_slice(&order, [order.len()])?;
        let ord_idx = if device.is_cpu() { ord_cpu } else { ord_cpu.to_device(device)? };
        with_autocast(false, || -> Result<Tensor> {
            Ok(Tensor::cat(&[x1_hat_clean, x1_hat_corr], 0)?.index_select(0, &ord_idx)?.detach())
        })?
    };

    Ok((FuturePyramid { f3: fp.f3.detach(), f4: fp.f4.detach(), f5: fp.f5.detach() }, Some(causal_x1_hat_hi)))
}

/// Replace `high_indices` rows of `base` with `high`, keeping native `F16`/`F32` on GPU (where
/// `index_select_backward` natively supports `F16` via `F32` accumulation) while promoting
/// differentiable CPU `F16` tensors to `F32` because `CpuBackend::index_select_backward` is
/// `F32`-only. Zero gradients flow into the replaced `high_indices` rows of `base`.
pub(super) fn merge_future_pyramids(
    base: &FuturePyramid,
    high: &FuturePyramid,
    high_indices: &[u32],
    batch: usize,
) -> Result<FuturePyramid> {
    if high_indices.is_empty() {
        return Ok(base.clone());
    }
    if high_indices.len() == batch {
        return Ok(high.clone());
    }
    let dev = base.f3.device();
    let mut merge: Vec<u32> = (0..batch as u32).collect();
    for (pos, &lane) in high_indices.iter().enumerate() {
        merge[lane as usize] = (batch + pos) as u32;
    }
    let merge_cpu = Tensor::from_slice(&merge, [batch])?;
    let merge_idx = if dev.is_cpu() { merge_cpu } else { merge_cpu.to_device(dev)? };
    let merge_lvl = |b_lvl: &Tensor, h_lvl: &Tensor| -> Result<Tensor> {
        if dev.is_cpu()
            && (b_lvl.dtype() == DType::F16 || h_lvl.dtype() == DType::F16)
            && (b_lvl.requires_grad() || h_lvl.requires_grad())
            && folo_core::is_grad_enabled()
        {
            let b_f32 = match_dtype(b_lvl, DType::F32)?;
            let h_f32 = match_dtype(h_lvl, DType::F32)?;
            Ok(Tensor::cat(&[b_f32, h_f32], 0)?.index_select(0, &merge_idx)?)
        } else {
            let h_matched = match_dtype(h_lvl, b_lvl.dtype())?;
            Ok(Tensor::cat(&[b_lvl.clone(), h_matched], 0)?.index_select(0, &merge_idx)?)
        }
    };
    Ok(FuturePyramid {
        f3: merge_lvl(&base.f3, &high.f3)?,
        f4: merge_lvl(&base.f4, &high.f4)?,
        f5: merge_lvl(&base.f5, &high.f5)?,
    })
}

/// Assemble detached clean next-frame neck features (`target_neck`) for JEPA `future_feat` by
/// reusing uncorrupted (`!corrupted_mask[bi]`) rows of `raw_corrupt_neck` (already computed during
/// `TemporalOcclusionTraining` before `PredictiveFusionGate`) and running `no_grad`
/// `forward_neck_inputs_opt(..., false) + neck.forward_from_inputs` ONLY on corrupted rows.
pub(super) fn build_target_neck_reusing_clean_rows(
    model: &FoloOmniModel,
    x1_f32: &Tensor,
    raw_corrupt_neck: &OmniNeckFeatures,
    corrupted_mask: &[bool],
) -> Result<OmniNeckFeatures> {
    let _ng = no_grad();
    let b = corrupted_mask.len();
    let corr_idx: Vec<u32> =
        corrupted_mask.iter().enumerate().filter_map(|(bi, &c)| c.then_some(bi as u32)).collect();
    if corr_idx.is_empty() {
        return Ok(OmniNeckFeatures {
            n3: raw_corrupt_neck.n3.detach(),
            n4: raw_corrupt_neck.n4.detach(),
            n5: raw_corrupt_neck.n5.detach(),
        });
    }
    if corr_idx.len() == b {
        let x1_cast = match_dtype(x1_f32, model.weight_dtype())?;
        let pyr_next = model.encoder.forward_neck_inputs_opt(&x1_cast, false)?;
        return model.neck.forward_from_inputs(&pyr_next);
    }

    let dev = x1_f32.device();
    let k = corr_idx.len();
    let idx_cpu = Tensor::from_slice(&corr_idx, [k])?;
    let idx_dev = if dev.is_cpu() { idx_cpu } else { idx_cpu.to_device(dev)? };
    let x1_sub = x1_f32.index_select(0, &idx_dev)?;
    let x1_sub_cast = match_dtype(&x1_sub, model.weight_dtype())?;
    let corr_pyr = model.encoder.forward_neck_inputs_opt(&x1_sub_cast, false)?;
    let corr_neck = model.neck.forward_from_inputs(&corr_pyr)?;

    let mut merge: Vec<u32> = (0..b as u32).collect();
    for (pos, &lane) in corr_idx.iter().enumerate() {
        merge[lane as usize] = (b + pos) as u32;
    }
    let merge_cpu = Tensor::from_slice(&merge, [b])?;
    let merge_idx = if dev.is_cpu() { merge_cpu } else { merge_cpu.to_device(dev)? };

    let merge_lvl = |raw_lvl: &Tensor, corr_lvl: &Tensor| -> Result<Tensor> {
        let r_det = raw_lvl.detach();
        let c_det = match_dtype(&corr_lvl.detach(), r_det.dtype())?;
        Ok(Tensor::cat(&[r_det, c_det], 0)?.index_select(0, &merge_idx)?)
    };
    Ok(OmniNeckFeatures {
        n3: merge_lvl(&raw_corrupt_neck.n3, &corr_neck.n3)?,
        n4: merge_lvl(&raw_corrupt_neck.n4, &corr_neck.n4)?,
        n5: merge_lvl(&raw_corrupt_neck.n5, &corr_neck.n5)?,
    })
}

/// Compute a strictly causal high-`t` (`t > 0.5`) [`FuturePyramid`] on `high_t_idx` with ZERO
/// ground-truth `x1` leakage by synthesizing `x_t_hat = (1 - t) * z0 + t * x1_hat_causal.detach()`
/// from a `no_grad` `t = 0, z0 = 0` self-prediction (reusing `x1_hat_causal_hi` already sliced to
/// `high_t_idx` from `TemporalOcclusionTraining` when available) and running only the dynamics
/// encoder + bottleneck (`predict_future_pyramid_only`).
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_causal_high_t_future_pyramid(
    model: &FoloOmniModel,
    x1_hat_causal_hi: Option<&Tensor>,
    z0: &Tensor,
    ctx_noisy: &Tensor,
    t_vals: &[f32],
    tau_dev: &Tensor,
    action_in: &Tensor,
    memory: Option<&Tensor>,
    perception_ctx: Option<&OmniPerceptionContext>,
    high_t_idx: &[u32],
    batch: usize,
    device: Device,
) -> Result<FuturePyramid> {
    let k = high_t_idx.len();
    debug_assert!(k > 0 && k <= batch);
    let all_high = k == batch;

    let idx_dev = if all_high {
        None
    } else {
        let idx_cpu = Tensor::from_slice(high_t_idx, [k])?;
        Some(if device.is_cpu() { idx_cpu } else { idx_cpu.to_device(device)? })
    };
    let pick = |t: &Tensor| -> Result<Tensor> {
        match &idx_dev {
            Some(idx) => index_select_batch_amp_safe(t, idx),
            None => Ok(t.clone()),
        }
    };

    let z0_hi = pick(z0)?;
    let ctx_hi = pick(ctx_noisy)?;
    let tau_hi = pick(tau_dev)?;
    let act_hi = pick(action_in)?;
    let mem_hi = memory.map(&pick).transpose()?;
    let pctx_hi = match (perception_ctx, &idx_dev) {
        (Some(p), Some(idx)) => Some(select_perception_ctx(p, idx, k, batch)?),
        (Some(p), None) => Some(p.clone()),
        (None, _) => None,
    };

    let x1_hat_hi = if let Some(hi) = x1_hat_causal_hi {
        hi.detach()
    } else {
        let _ng = no_grad();
        let z0_det = Tensor::zeros_with(z0_hi.dims(), DType::F32, device)?;
        let t_zero = Tensor::zeros_with([k], DType::F32, device)?;
        let mem_hi_det = mem_hi.as_ref().map(Tensor::detach);
        let pctx_hi_det = pctx_hi.as_ref().map(detach_perception_ctx);
        let prior_sub = model.predict_velocity_omni_opts(
            &z0_det,
            &ctx_hi,
            &t_zero,
            &tau_hi,
            &act_hi,
            mem_hi_det.as_ref(),
            pctx_hi_det.as_ref(),
            OmniVelocityOpts { emit_future: false, compute_reward_done: false },
        )?;
        with_autocast(false, || -> Result<Tensor> {
            let v_f32 = match_dtype(&prior_sub.velocity, DType::F32)?;
            let clamped = if model.config().latent_space { v_f32 } else { v_f32.clamp(-1.0, 1.0)? };
            Ok(clamped.detach())
        })?
    };

    let (t_hi_dev, x_t_hat) = with_autocast(false, || -> Result<(Tensor, Tensor)> {
        let t_hi_vals: Vec<f32> = high_t_idx.iter().map(|&i| t_vals[i as usize]).collect();
        let t_hi_dev = to_device_f32(&t_hi_vals, [k], device)?;
        let t_hi_4d = t_hi_dev.reshape([k, 1, 1, 1])?;
        let one_minus_hi = t_hi_4d.rsub_scalar(1.0)?;
        let x_t_hat = one_minus_hi.mul(&z0_hi)?.add(&t_hi_4d.mul(&x1_hat_hi)?)?.detach();
        Ok((t_hi_dev, x_t_hat))
    })?;

    model.predict_future_pyramid_only(
        &x_t_hat,
        &ctx_hi,
        &t_hi_dev,
        &tau_hi,
        &act_hi,
        mem_hi.as_ref(),
        pctx_hi.as_ref(),
    )
}
