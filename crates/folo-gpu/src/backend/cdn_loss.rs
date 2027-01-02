//! Differentiable fused WebGPU-portable `SparseQueryRefiner` CDN loss wrappers:
//! - [`try_sparse_cdn_decode`]: single-dispatch non-grad DFL box decode for `prepare_dn_batch`.
//! - [`try_sparse_cdn_box_loss`]: fused DFL decode + CIoU + Charbonnier L1 + optional IoU BCE
//!   forward and analytical backward (also supporting differentiable iterative `pd_boxes`!).
//! - [`try_sparse_cdn_cls_loss`]: fused CDN classification loss forward and analytical backward
//!   supporting Plain BCE, MAL, VFL, and QFL.

use folo_core::{DType as CoreDType, Result, Tensor};

use super::bilinear_pts::try_with_views_bounded;
use super::convert::Core;
use super::storage::{Dense, alloc_poison_min4, contiguous_raw_view};
use super::tensor_from_buffer;
use super::validate::{
    all_storage_fit, check_device_eq, check_gen, check_gens, check_layout_fits, check_views_f32, ctx_ready,
    inv_arg, not_supported, prep_f32_grad,
};
use super::vision::storage_fits;
use crate::context::GpuContext;
use crate::detect::ClsLossKind;
use crate::kernels::vision::{self, BufSlice, CdnBoxParams, CdnClsParams};
use crate::pool::GpuBuffer;
use crate::profile;

/// Hyperparameters for [`try_sparse_cdn_box_loss`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CdnBoxLossConfig {
    /// DFL bins per box side (`>= 2`).
    pub reg_max: usize,
    /// Pixels removed per side after DFL decode (`0..=4`).
    pub dfl_margin: u32,
    /// Input image height in pixels (`> 0`).
    pub img_h: f32,
    /// Input image width in pixels (`> 0`).
    pub img_w: f32,
    /// Combined box loss multiplier (`box_gain / norm_pos >= 0`).
    pub box_scale: f32,
    /// Combined IoU BCE loss multiplier (`iou_loss_gain / norm_pos >= 0`; `0.0` disables IoU term).
    pub iou_scale: f32,
    /// When `true` and `d_box.requires_grad()`, attaches a lightweight differentiable backward node
    /// (`sparse_cdn_decode_bwd`) to `pd_boxes` so iterative CDN layers propagate box gradients into
    /// `d_box` with zero redundant forward decode.
    pub need_boxes_grad: bool,
}

/// Outputs of [`try_sparse_cdn_box_loss`].
pub struct CdnBoxLossOutput {
    /// Scalar `F32` `[]` combined CDN box + optional IoU quality loss.
    pub loss: Tensor,
    /// Detached `[N]` `F32` `clamp(iou, 0.0, 1.0)` ready for [`try_sparse_cdn_cls_loss`].
    pub iou_det: Tensor,
    /// Decoded pixel-space boxes `[N, 4]` (`F32`, `[x1, y1, x2, y2]`); differentiable w.r.t. `d_box`
    /// when `cfg.need_boxes_grad` is `true` and `d_box.requires_grad()`, detached otherwise.
    pub pd_boxes: Tensor,
}

/// Hyperparameters for [`try_sparse_cdn_cls_loss`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CdnClsLossConfig {
    /// Classification loss family (`Bce`, `Vfl`, `Qfl`).
    pub cls_loss: ClsLossKind,
    /// MAL background exponent (used when `cls_loss == ClsLossKind::Bce`, `0.0` = plain BCE).
    pub mal_gamma: f32,
    /// VFL negative weight `alpha` (used when `cls_loss == ClsLossKind::Vfl`).
    pub vfl_alpha: f32,
    /// VFL negative focal exponent `gamma` (used when `cls_loss == ClsLossKind::Vfl`).
    pub vfl_gamma: f32,
    /// QFL focal exponent `beta` (used when `cls_loss == ClsLossKind::Qfl`).
    pub qfl_beta: f32,
    /// Combined classification loss multiplier (`cls_gain / norm_pos >= 0`).
    pub cls_scale: f32,
}

/// Check left-to-right and right-to-left products of `dims` so pathological zero-dim shapes never overflow.
fn checked_leading_and_total(dims: &[usize], last: usize) -> Option<(usize, usize)> {
    if dims.len() < 2 || *dims.last()? != last {
        return None;
    }
    let mut lead = 1usize;
    for &d in &dims[..dims.len() - 1] {
        lead = lead.checked_mul(d)?;
    }
    let mut rev = last;
    for &d in dims[..dims.len() - 1].iter().rev() {
        rev = rev.checked_mul(d)?;
    }
    let total = lead.checked_mul(last)?;
    (total == rev).then_some((lead, total))
}

fn slice_of<'a>((d, off): &'a (Dense<'a>, usize)) -> BufSlice<'a> {
    BufSlice::new(d.raw(), *off)
}

fn backing_bufs_fit(
    ctx: &GpuContext,
    views: &[folo_core::backend::View<'_>],
    op: &'static str,
) -> Result<bool> {
    for v in views {
        check_layout_fits(v.layout, v.storage.len(), op)?;
        let buf = super::raw_storage_buf(v.storage).ok_or_else(|| not_supported(op))?;
        if v.layout.numel() > 0 && !storage_fits(ctx, buf.size()) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Non-grad single-dispatch GPU DFL box decode for `prepare_dn_batch`:
/// given `box_logits: [..., 4 * reg_max]` (`F32`) and `anchors_and_weight: [4, N]` (`F32`, rows
/// `[ax, ay, st, pos_weight]`), returns decoded pixel-space boxes `[N, 4]` (`F32`, `[x1, y1, x2, y2]`)
/// reading zero-copy contiguous views (including `narrow` slices into a packed staging buffer).
///
/// Returns `Ok(None)` on CPU, when gradients are required on inputs, or when shapes/dtypes/limits
/// fall outside the kernel contract; returns `Err(DeviceMismatch)` / `Err(InvalidArgument)` for
/// mismatched devices or `reg_max < 2`.
pub fn try_sparse_cdn_decode(
    box_logits: &Tensor,
    anchors_and_weight: &Tensor,
    reg_max: usize,
    dfl_margin: u32,
) -> Result<Option<Tensor>> {
    const OP: &str = "sparse_cdn_decode";

    let dev = box_logits.device();
    check_device_eq(OP, dev, anchors_and_weight.device())?;
    if reg_max < 2 {
        return Err(inv_arg(OP, format!("reg_max must be >= 2, got {reg_max}")));
    }
    if dev.is_cpu() {
        return Ok(None);
    }
    if folo_core::is_grad_enabled() && (box_logits.requires_grad() || anchors_and_weight.requires_grad()) {
        return Ok(None);
    }
    if box_logits.dtype() != CoreDType::F32 || anchors_and_weight.dtype() != CoreDType::F32 {
        return Ok(None);
    }
    let Some(ch_box) = reg_max.checked_mul(4) else { return Ok(None) };
    let Some((n, box_elems)) = checked_leading_and_total(box_logits.dims(), ch_box) else {
        return Ok(None);
    };
    if anchors_and_weight.dims() != [4, n] {
        return Ok(None);
    }
    let Some(anc_elems) = n.checked_mul(4) else { return Ok(None) };
    if box_elems.max(anc_elems) > u32::MAX as usize {
        return Ok(None);
    }
    let Some(ctx) = ctx_ready(dev, 3, false) else { return Ok(None) };
    if !all_storage_fit(&ctx, &[(CoreDType::F32, box_elems), (CoreDType::F32, anc_elems)]) {
        return Ok(None);
    }

    let _p = profile::scope(|| format!("sparse_cdn_decode_fwd n={n} r={reg_max} m={dfl_margin}"));
    let out_buf = alloc_poison_min4(&ctx, CoreDType::F32, anc_elems)?;
    let ran = try_with_views_bounded(OP, &[box_logits, anchors_and_weight], |views| -> Result<bool> {
        check_views_f32(OP, dev, views)?;
        if !backing_bufs_fit(&ctx, views, OP)? {
            return Ok(false);
        }
        if n > 0 {
            let b = contiguous_raw_view(&ctx, &views[0], OP)?;
            let a = contiguous_raw_view(&ctx, &views[1], OP)?;
            vision::sparse_cdn_decode_fwd(
                &ctx,
                slice_of(&b),
                slice_of(&a),
                out_buf.raw(),
                n,
                reg_max,
                dfl_margin,
            )
            .core()?;
        }
        Ok(true)
    })?;
    if !ran {
        return Ok(None);
    }
    tensor_from_buffer(dev, CoreDType::F32, [n, 4], out_buf).map(Some)
}

/// Differentiable fused WebGPU-portable `SparseQueryRefiner` CDN box + optional IoU quality loss:
/// given detached `dn_box_base` (`[..., 4 * reg_max]`), differentiable `d_box` (same shape),
/// optional differentiable `d_iou` (`numel == N`), detached `anchors_and_weight` (`[4, N]`:
/// `[ax, ay, st, pos_weight]`), and detached `gt_boxes` (`[N, 4]`), computes in a single fused
/// forward pass (+ tiny 1-WG reduction when `N > 128`):
/// - `loss`: scalar `F32` `[]` weighted CIoU + Charbonnier normalized L1 + optional IoU BCE loss;
/// - `iou_det`: detached `[N]` `F32` `clamp(iou, 0, 1)`;
/// - `pd_boxes`: `[N, 4]` `F32` decoded pixel boxes (also differentiable w.r.t. `d_box` via
///   `sparse_cdn_decode_bwd` when `cfg.need_boxes_grad` is `true` for iterative CDN layers).
///
/// Reads contiguous offset views (such as `narrow` slices of a packed `DnBatch`) zero-copy,
/// uses strictly `<= 8` storage buffers with zero subgroups and zero float atomics, supports
/// `ForwardPlans` under `no_grad`, `GradScaler`, `PoisonGuard`, `ModifiedInPlace`, and `N == 0`.
pub fn try_sparse_cdn_box_loss(
    dn_box_base: &Tensor,
    d_box: &Tensor,
    d_iou: Option<&Tensor>,
    anchors_and_weight: &Tensor,
    gt_boxes: &Tensor,
    cfg: CdnBoxLossConfig,
) -> Result<Option<CdnBoxLossOutput>> {
    const OP: &str = "sparse_cdn_box_loss";
    const OP_BWD: &str = "sparse_cdn_box_loss_bwd";
    const OP_NODE: &str = "sparse_cdn_box_loss_gpu";
    const OP_DEC_BWD: &str = "sparse_cdn_decode_bwd";
    const OP_DEC_NODE: &str = "sparse_cdn_decode_gpu";

    let dev = d_box.device();
    check_device_eq(OP, dev, dn_box_base.device())?;
    check_device_eq(OP, dev, anchors_and_weight.device())?;
    check_device_eq(OP, dev, gt_boxes.device())?;
    if let Some(di) = d_iou {
        check_device_eq(OP, dev, di.device())?;
    }
    if cfg.reg_max < 2 {
        return Err(inv_arg(OP, format!("reg_max must be >= 2, got {}", cfg.reg_max)));
    }
    if !cfg.img_w.is_finite() || cfg.img_w <= 0.0 || !cfg.img_h.is_finite() || cfg.img_h <= 0.0 {
        return Err(inv_arg(
            OP,
            format!("img_w/img_h must be finite and > 0, got ({}, {})", cfg.img_w, cfg.img_h),
        ));
    }
    if !cfg.box_scale.is_finite() || cfg.box_scale < 0.0 || !cfg.iou_scale.is_finite() || cfg.iou_scale < 0.0
    {
        return Err(inv_arg(
            OP,
            format!(
                "box_scale/iou_scale must be finite and >= 0, got ({}, {})",
                cfg.box_scale, cfg.iou_scale
            ),
        ));
    }
    if dev.is_cpu() {
        return Ok(None);
    }

    let grad_on = folo_core::is_grad_enabled();
    if grad_on
        && (dn_box_base.requires_grad() || anchors_and_weight.requires_grad() || gt_boxes.requires_grad())
    {
        return Ok(None);
    }
    let has_iou = d_iou.is_some() && cfg.iou_scale > 0.0;
    let active_iou = has_iou.then(|| d_iou.expect("has_iou"));
    if dn_box_base.dtype() != CoreDType::F32
        || d_box.dtype() != CoreDType::F32
        || anchors_and_weight.dtype() != CoreDType::F32
        || gt_boxes.dtype() != CoreDType::F32
        || active_iou.is_some_and(|t| t.dtype() != CoreDType::F32)
    {
        return Ok(None);
    }
    let Some(ch_box) = cfg.reg_max.checked_mul(4) else { return Ok(None) };
    if dn_box_base.dims() != d_box.dims() {
        return Ok(None);
    }
    let Some((n, box_elems)) = checked_leading_and_total(d_box.dims(), ch_box) else {
        return Ok(None);
    };
    if anchors_and_weight.dims() != [4, n] || gt_boxes.dims() != [n, 4] {
        return Ok(None);
    }
    if let Some(di) = active_iou
        && di.numel() != n
    {
        return Ok(None);
    }
    let Some(box4_elems) = n.checked_mul(4) else { return Ok(None) };
    if box_elems.max(box4_elems) > u32::MAX as usize {
        return Ok(None);
    }

    let Some(ctx) = ctx_ready(dev, 8, false) else { return Ok(None) };
    if !all_storage_fit(
        &ctx,
        &[
            (CoreDType::F32, box_elems),
            (CoreDType::F32, box4_elems),
            (CoreDType::F32, n.max(1)),
            (CoreDType::F32, 256),
        ],
    ) {
        return Ok(None);
    }

    let (base_saved, dbox_saved, anc_saved, gt_saved) =
        (dn_box_base.detach(), d_box.detach(), anchors_and_weight.detach(), gt_boxes.detach());
    let diou_saved = active_iou.map(Tensor::detach);
    let params = CdnBoxParams {
        n,
        reg_max: cfg.reg_max,
        dfl_margin: cfg.dfl_margin,
        img_w: cfg.img_w,
        img_h: cfg.img_h,
        box_scale: cfg.box_scale,
        iou_scale: if has_iou { cfg.iou_scale } else { 0.0 },
    };

    let _p = profile::scope(|| {
        format!("sparse_cdn_box_fwd n={n} r={} m={} iou={has_iou}", cfg.reg_max, cfg.dfl_margin)
    });
    let pd_buf = alloc_poison_min4(&ctx, CoreDType::F32, box4_elems)?;
    let iou_buf = alloc_poison_min4(&ctx, CoreDType::F32, n)?;
    let loss_buf = alloc_poison_min4(&ctx, CoreDType::F32, 1)?;

    let lock4 = [&base_saved, &dbox_saved, &anc_saved, &gt_saved];
    let lock5;
    let lock_list: &[&Tensor] = if let Some(di) = &diou_saved {
        lock5 = [&base_saved, &dbox_saved, &anc_saved, &gt_saved, di];
        &lock5
    } else {
        &lock4
    };
    let gens_opt = try_with_views_bounded(OP, lock_list, |views| -> Result<Option<[u64; 5]>> {
        check_views_f32(OP, dev, views)?;
        if !backing_bufs_fit(&ctx, views, OP)? {
            return Ok(None);
        }
        let gens = [
            base_saved.storage_write_generation(),
            dbox_saved.storage_write_generation(),
            anc_saved.storage_write_generation(),
            gt_saved.storage_write_generation(),
            diou_saved.as_ref().map_or(0, Tensor::storage_write_generation),
        ];
        if n == 0 {
            ctx.clear(loss_buf.raw(), 4);
        } else {
            let [s0, s1, s2, s3] = [
                contiguous_raw_view(&ctx, &views[0], OP)?,
                contiguous_raw_view(&ctx, &views[1], OP)?,
                contiguous_raw_view(&ctx, &views[2], OP)?,
                contiguous_raw_view(&ctx, &views[3], OP)?,
            ];
            let s4 = has_iou.then(|| contiguous_raw_view(&ctx, &views[4], OP)).transpose()?;
            vision::sparse_cdn_box_fwd(
                &ctx,
                slice_of(&s0),
                slice_of(&s1),
                slice_of(&s2),
                slice_of(&s3),
                s4.as_ref().map(slice_of),
                pd_buf.raw(),
                iou_buf.raw(),
                loss_buf.raw(),
                &params,
            )
            .core()?;
        }
        Ok(Some(gens))
    })?;
    let Some(gens) = gens_opt else { return Ok(None) };

    let mut loss = tensor_from_buffer(dev, CoreDType::F32, [], loss_buf)?;
    let iou_det = tensor_from_buffer(dev, CoreDType::F32, [n], iou_buf)?;
    let mut pd_boxes = tensor_from_buffer(dev, CoreDType::F32, [n, 4], pd_buf)?;

    let need_box = grad_on && d_box.requires_grad();
    let need_iou = grad_on && active_iou.is_some_and(Tensor::requires_grad);
    let dbox_shape = d_box.shape().clone();
    let diou_shape = active_iou.map(|t| t.shape().clone());

    if need_box || need_iou {
        let ctx_bwd = ctx.clone();
        let (bs, ds, ans, gts, dis) =
            (base_saved.clone(), dbox_saved.clone(), anc_saved.clone(), gt_saved.clone(), diou_saved.clone());
        let dbox_shape_l = dbox_shape.clone();
        let diou_shape_l = diou_shape.clone();
        let bwd_fn = move |g: &Tensor| -> Result<Vec<Option<Tensor>>> {
            let g_f32 = prep_f32_grad(g, dev, &[], OP_BWD)?;
            let gb_buf =
                need_box.then(|| alloc_poison_min4(&ctx_bwd, CoreDType::F32, box_elems)).transpose()?;
            let gi_buf = need_iou.then(|| alloc_poison_min4(&ctx_bwd, CoreDType::F32, n)).transpose()?;
            let verify_gens = || -> Result<()> {
                check_gens(OP_NODE, &[(&bs, gens[0]), (&ds, gens[1]), (&ans, gens[2]), (&gts, gens[3])])?;
                if let Some(di) = &dis {
                    check_gen(OP_NODE, di, gens[4])?;
                }
                Ok(())
            };
            if n == 0 {
                verify_gens()?;
            } else {
                let locks5 = [&g_f32, &bs, &ds, &ans, &gts];
                let locks6;
                let locks: &[&Tensor] = if let Some(di) = &dis {
                    locks6 = [&g_f32, &bs, &ds, &ans, &gts, di];
                    &locks6
                } else {
                    &locks5
                };
                try_with_views_bounded(OP_BWD, locks, |views| -> Result<()> {
                    check_views_f32(OP_BWD, dev, views)?;
                    verify_gens()?;
                    let [s0, s1, s2, s3, s4] = [
                        contiguous_raw_view(&ctx_bwd, &views[0], OP_BWD)?,
                        contiguous_raw_view(&ctx_bwd, &views[1], OP_BWD)?,
                        contiguous_raw_view(&ctx_bwd, &views[2], OP_BWD)?,
                        contiguous_raw_view(&ctx_bwd, &views[3], OP_BWD)?,
                        contiguous_raw_view(&ctx_bwd, &views[4], OP_BWD)?,
                    ];
                    let s5 = has_iou.then(|| contiguous_raw_view(&ctx_bwd, &views[5], OP_BWD)).transpose()?;
                    let _p = profile::scope(|| {
                        format!(
                            "sparse_cdn_box_bwd n={n} r={} m={} box={need_box} iou={need_iou}",
                            params.reg_max, params.dfl_margin
                        )
                    });
                    vision::sparse_cdn_box_bwd(
                        &ctx_bwd,
                        slice_of(&s1),
                        slice_of(&s2),
                        slice_of(&s3),
                        slice_of(&s4),
                        s5.as_ref().map(slice_of),
                        slice_of(&s0),
                        gb_buf.as_ref().map(GpuBuffer::raw),
                        gi_buf.as_ref().map(GpuBuffer::raw),
                        &params,
                    )
                    .core()
                })?;
            }
            let d_box_out = gb_buf
                .map(|b| tensor_from_buffer(dev, CoreDType::F32, dbox_shape_l.clone(), b))
                .transpose()?;
            let mut out = vec![d_box_out];
            if has_iou {
                let d_iou_out = gi_buf
                    .map(|b| {
                        tensor_from_buffer(dev, CoreDType::F32, diou_shape_l.clone().expect("diou_shape"), b)
                    })
                    .transpose()?;
                out.push(d_iou_out);
            }
            Ok(out)
        };
        loss = if let Some(di) = active_iou {
            let saved = [dn_box_base, d_box, anchors_and_weight, gt_boxes, di];
            Tensor::custom_op_only_saved(OP_NODE, &[d_box, di], &saved, loss, bwd_fn)?
        } else {
            let saved = [dn_box_base, d_box, anchors_and_weight, gt_boxes];
            Tensor::custom_op_only_saved(OP_NODE, &[d_box], &saved, loss, bwd_fn)?
        };
    }

    if cfg.need_boxes_grad && need_box {
        let ctx_dec = ctx.clone();
        let saved = [dn_box_base, d_box, anchors_and_weight];
        pd_boxes = Tensor::custom_op_only_saved(OP_DEC_NODE, &[d_box], &saved, pd_boxes, move |g| {
            let g_f32 = prep_f32_grad(g, dev, &[n, 4], OP_DEC_BWD)?;
            let gb_buf = alloc_poison_min4(&ctx_dec, CoreDType::F32, box_elems)?;
            let dec_gens = [(&base_saved, gens[0]), (&dbox_saved, gens[1]), (&anc_saved, gens[2])];
            if n == 0 {
                check_gens(OP_DEC_NODE, &dec_gens)?;
            } else {
                try_with_views_bounded(
                    OP_DEC_BWD,
                    &[&g_f32, &base_saved, &dbox_saved, &anc_saved],
                    |views| -> Result<()> {
                        check_views_f32(OP_DEC_BWD, dev, views)?;
                        check_gens(OP_DEC_NODE, &dec_gens)?;
                        let [s0, s1, s2, s3] = [
                            contiguous_raw_view(&ctx_dec, &views[0], OP_DEC_BWD)?,
                            contiguous_raw_view(&ctx_dec, &views[1], OP_DEC_BWD)?,
                            contiguous_raw_view(&ctx_dec, &views[2], OP_DEC_BWD)?,
                            contiguous_raw_view(&ctx_dec, &views[3], OP_DEC_BWD)?,
                        ];
                        let _p = profile::scope(|| {
                            format!(
                                "sparse_cdn_decode_bwd n={n} r={} m={}",
                                params.reg_max, params.dfl_margin
                            )
                        });
                        vision::sparse_cdn_decode_bwd(
                            &ctx_dec,
                            slice_of(&s1),
                            slice_of(&s2),
                            slice_of(&s3),
                            slice_of(&s0),
                            gb_buf.raw(),
                            n,
                            params.reg_max,
                            params.dfl_margin,
                        )
                        .core()
                    },
                )?;
            }
            Ok(vec![Some(tensor_from_buffer(dev, CoreDType::F32, dbox_shape.clone(), gb_buf)?)])
        })?;
    }

    Ok(Some(CdnBoxLossOutput { loss, iou_det, pd_boxes }))
}

/// Differentiable fused WebGPU-portable `SparseQueryRefiner` CDN classification loss supporting
/// Plain BCE, MAL (`mal_gamma > 0`), VFL, and QFL (`qfl_beta >= 0`):
/// given detached `dn_cls_base` (`[..., nc]`), differentiable `d_cls` (same shape), detached
/// `pos_onehot` (`[N, nc]` or same shape), `pos_weight` (`[N]` or `[N, 1]`), `active_mask`
/// (`[N]` or `[N, 1]`), and `iou_det` (`[N]`), computes scalar `F32` `[]` classification loss
/// in 1–2 dispatches and exact analytical `d_cls` gradient in 1 dispatch (`<= 8` storage buffers,
/// zero subgroups, zero float atomics, zero-copy offset views into packed `DnBatch`).
#[allow(clippy::too_many_arguments)]
pub fn try_sparse_cdn_cls_loss(
    dn_cls_base: &Tensor,
    d_cls: &Tensor,
    pos_onehot: &Tensor,
    pos_weight: &Tensor,
    active_mask: &Tensor,
    iou_det: &Tensor,
    cfg: CdnClsLossConfig,
) -> Result<Option<Tensor>> {
    const OP: &str = "sparse_cdn_cls_loss";
    const OP_BWD: &str = "sparse_cdn_cls_loss_bwd";
    const OP_NODE: &str = "sparse_cdn_cls_loss_gpu";

    let dev = d_cls.device();
    for other in [dn_cls_base, pos_onehot, pos_weight, active_mask, iou_det] {
        check_device_eq(OP, dev, other.device())?;
    }
    if !cfg.cls_scale.is_finite() || cfg.cls_scale < 0.0 {
        return Err(inv_arg(OP, format!("cls_scale must be finite and >= 0, got {}", cfg.cls_scale)));
    }
    match cfg.cls_loss {
        ClsLossKind::Bce if !cfg.mal_gamma.is_finite() || cfg.mal_gamma < 0.0 => {
            return Err(inv_arg(OP, format!("mal_gamma must be finite and >= 0, got {}", cfg.mal_gamma)));
        }
        ClsLossKind::Vfl
            if !cfg.vfl_alpha.is_finite()
                || cfg.vfl_alpha < 0.0
                || !cfg.vfl_gamma.is_finite()
                || cfg.vfl_gamma < 0.0 =>
        {
            return Err(inv_arg(
                OP,
                format!("invalid vfl_alpha={} / vfl_gamma={}", cfg.vfl_alpha, cfg.vfl_gamma),
            ));
        }
        ClsLossKind::Qfl if !cfg.qfl_beta.is_finite() || cfg.qfl_beta < 0.0 => {
            return Err(inv_arg(OP, format!("qfl_beta must be finite and >= 0, got {}", cfg.qfl_beta)));
        }
        _ => {}
    }
    if dev.is_cpu() {
        return Ok(None);
    }

    let grad_on = folo_core::is_grad_enabled();
    if grad_on
        && (dn_cls_base.requires_grad()
            || pos_onehot.requires_grad()
            || pos_weight.requires_grad()
            || active_mask.requires_grad()
            || iou_det.requires_grad())
    {
        return Ok(None);
    }
    if [dn_cls_base, d_cls, pos_onehot, pos_weight, active_mask, iou_det]
        .iter()
        .any(|t| t.dtype() != CoreDType::F32)
    {
        return Ok(None);
    }
    if dn_cls_base.dims() != d_cls.dims() || d_cls.rank() < 2 {
        return Ok(None);
    }
    let nc = *d_cls.dims().last().expect("rank >= 2");
    let Some((n, total)) = checked_leading_and_total(d_cls.dims(), nc) else {
        return Ok(None);
    };
    let onehot_ok = pos_onehot.dims() == [n, nc] || pos_onehot.dims() == d_cls.dims();
    let pw_ok = pos_weight.dims() == [n] || pos_weight.dims() == [n, 1];
    let am_ok = active_mask.dims() == [n] || active_mask.dims() == [n, 1];
    if !onehot_ok || !pw_ok || !am_ok || iou_det.dims() != [n] {
        return Ok(None);
    }
    if total.max(n) > u32::MAX as usize {
        return Ok(None);
    }

    let track = grad_on && d_cls.requires_grad();
    let min_slots = if track { 8 } else { 7 };
    let Some(ctx) = ctx_ready(dev, min_slots, false) else { return Ok(None) };
    if !all_storage_fit(&ctx, &[(CoreDType::F32, total), (CoreDType::F32, n.max(1)), (CoreDType::F32, 256)]) {
        return Ok(None);
    }

    let (cb_saved, dc_saved, oh_saved, pw_saved, am_saved, iou_saved) = (
        dn_cls_base.detach(),
        d_cls.detach(),
        pos_onehot.detach(),
        pos_weight.detach(),
        active_mask.detach(),
        iou_det.detach(),
    );
    let params = CdnClsParams {
        n,
        nc,
        cls_loss: cfg.cls_loss,
        mal_gamma: cfg.mal_gamma,
        vfl_alpha: cfg.vfl_alpha,
        vfl_gamma: cfg.vfl_gamma,
        qfl_beta: cfg.qfl_beta,
        cls_scale: cfg.cls_scale,
    };

    let _p = profile::scope(|| format!("sparse_cdn_cls_fwd n={n} nc={nc} {:?}", cfg.cls_loss));
    let loss_buf = alloc_poison_min4(&ctx, CoreDType::F32, 1)?;
    let gens_opt = try_with_views_bounded(
        OP,
        &[&cb_saved, &dc_saved, &oh_saved, &pw_saved, &am_saved, &iou_saved],
        |views| -> Result<Option<[u64; 6]>> {
            check_views_f32(OP, dev, views)?;
            if !backing_bufs_fit(&ctx, views, OP)? {
                return Ok(None);
            }
            let gens = [
                cb_saved.storage_write_generation(),
                dc_saved.storage_write_generation(),
                oh_saved.storage_write_generation(),
                pw_saved.storage_write_generation(),
                am_saved.storage_write_generation(),
                iou_saved.storage_write_generation(),
            ];
            if total == 0 {
                ctx.clear(loss_buf.raw(), 4);
            } else {
                let [s0, s1, s2, s3, s4, s5] = [
                    contiguous_raw_view(&ctx, &views[0], OP)?,
                    contiguous_raw_view(&ctx, &views[1], OP)?,
                    contiguous_raw_view(&ctx, &views[2], OP)?,
                    contiguous_raw_view(&ctx, &views[3], OP)?,
                    contiguous_raw_view(&ctx, &views[4], OP)?,
                    contiguous_raw_view(&ctx, &views[5], OP)?,
                ];
                vision::sparse_cdn_cls_fwd(
                    &ctx,
                    slice_of(&s0),
                    slice_of(&s1),
                    slice_of(&s2),
                    slice_of(&s3),
                    slice_of(&s4),
                    slice_of(&s5),
                    loss_buf.raw(),
                    &params,
                )
                .core()?;
            }
            Ok(Some(gens))
        },
    )?;
    let Some(gens) = gens_opt else { return Ok(None) };

    let loss = tensor_from_buffer(dev, CoreDType::F32, [], loss_buf)?;
    if !track {
        return Ok(Some(loss));
    }

    let ctx_bwd = ctx.clone();
    let dcls_shape = d_cls.shape().clone();
    let saved = [dn_cls_base, d_cls, pos_onehot, pos_weight, active_mask, iou_det];
    Tensor::custom_op_only_saved(OP_NODE, &[d_cls], &saved, loss, move |g| {
        let g_f32 = prep_f32_grad(g, dev, &[], OP_BWD)?;
        let gc_buf = alloc_poison_min4(&ctx_bwd, CoreDType::F32, total)?;
        let cls_gens = [
            (&cb_saved, gens[0]),
            (&dc_saved, gens[1]),
            (&oh_saved, gens[2]),
            (&pw_saved, gens[3]),
            (&am_saved, gens[4]),
            (&iou_saved, gens[5]),
        ];
        if total == 0 {
            check_gens(OP_NODE, &cls_gens)?;
        } else {
            try_with_views_bounded(
                OP_BWD,
                &[&g_f32, &cb_saved, &dc_saved, &oh_saved, &pw_saved, &am_saved, &iou_saved],
                |views| -> Result<()> {
                    check_views_f32(OP_BWD, dev, views)?;
                    check_gens(OP_NODE, &cls_gens)?;
                    let [s0, s1, s2, s3, s4, s5, s6] = [
                        contiguous_raw_view(&ctx_bwd, &views[0], OP_BWD)?,
                        contiguous_raw_view(&ctx_bwd, &views[1], OP_BWD)?,
                        contiguous_raw_view(&ctx_bwd, &views[2], OP_BWD)?,
                        contiguous_raw_view(&ctx_bwd, &views[3], OP_BWD)?,
                        contiguous_raw_view(&ctx_bwd, &views[4], OP_BWD)?,
                        contiguous_raw_view(&ctx_bwd, &views[5], OP_BWD)?,
                        contiguous_raw_view(&ctx_bwd, &views[6], OP_BWD)?,
                    ];
                    let _p =
                        profile::scope(|| format!("sparse_cdn_cls_bwd n={n} nc={nc} {:?}", params.cls_loss));
                    vision::sparse_cdn_cls_bwd(
                        &ctx_bwd,
                        slice_of(&s1),
                        slice_of(&s2),
                        slice_of(&s3),
                        slice_of(&s4),
                        slice_of(&s5),
                        slice_of(&s6),
                        slice_of(&s0),
                        gc_buf.raw(),
                        &params,
                    )
                    .core()
                },
            )?;
        }
        Ok(vec![Some(tensor_from_buffer(dev, CoreDType::F32, dcls_shape.clone(), gc_buf)?)])
    })
    .map(Some)
}
